# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Gated DeltaNet for all local Qwen3.5 heads, with parent-indexed Beam history."""

import torch
from vllm_ascend.attention.gdn import (
    PAD_SLOT_ID,
    DeviceOperator,
    causal_conv1d_fn,
    causal_conv1d_update,
    l2norm_fwd,
    recurrent_gated_delta_rule,
)
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule

from . import projections
from .beam_state import select_parents


def forward(self, st, hidden_states, output=None):
    name = self.prefix
    st.seen.add(name)
    qkvz, gates, wc = projections.gdn(self, st, hidden_states)
    n = qkvz.shape[0]
    if n != st.total_rows:
        raise RuntimeError("GDN input does not contain all token rows")
    layout = st.layout
    k_width, v_width = layout.key_dim, layout.value_dim
    qkv, z = qkvz.split([layout.conv_dim, v_width], -1)
    b, a = gates.chunk(2, -1)
    g, beta = DeviceOperator.fused_gdn_gating(
        self.A_log, a.contiguous(), b.contiguous(), self.dt_bias
    )
    qkv = qkv.contiguous()
    if st.prefill:
        conv = hidden_states.new_zeros((1, 3, layout.conv_dim))
        state = hidden_states.new_zeros((1, layout.v_heads, 128, 128), dtype=self.kv_cache[1].dtype)
    else:
        conv, state = (select_parents(v, st.all_parents) for v in st.gdn[name])
    if st.prefill:
        y = causal_conv1d_fn(
            qkv,
            wc,
            None,
            conv_states=conv,
            query_start_loc=st.query_start,
            cache_indices=st.static_slot,
            has_initial_state=st.no_initial_state,
            activation="silu",
            pad_slot_id=PAD_SLOT_ID,
            null_block_id=-1,
        )
    else:
        y = causal_conv1d_update(
            qkv,
            conv,
            wc,
            bias=None,
            activation="silu",
            conv_state_indices=st.slots,
            query_start_loc=st.query_start,
            max_query_len=1,
            null_block_id=-1,
            out=torch.empty_like(qkv),
        )
    q, k, v = [
        u.reshape(1, n, -1, 128).contiguous() for u in y.split([k_width, k_width, v_width], -1)
    ]
    if st.prefill:
        o, h = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=state,
            cu_seqlens=st.query_start,
            prebuilt_meta=st.prefill_chunk,
            output_final_state=True,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
        )
        state = h.transpose(-1, -2).contiguous().to(state.dtype)
    else:
        o = recurrent_gated_delta_rule(
            l2norm_fwd(q).squeeze(0),
            l2norm_fwd(k).squeeze(0),
            v.squeeze(0),
            state,
            g=g.squeeze(0),
            beta=beta.squeeze(0),
            scale=128**-0.5,
            actual_seq_lengths=st.decode_lengths,
            ssm_state_indices=st.slots,
        )
    if not st.is_last:
        st.gdn[name] = (conv, state)
    norm = self.norm(o.reshape(-1, 128), z.reshape(-1, 128)).reshape(n, v_width)
    return projections.output(self.out_proj, st, norm, output)
