# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Convert SIDs from codebook indices to the token IDs that requests carry.

Clients import this module, so it needs NumPy only, not Torch or vLLM.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

ONEREC_SID_TOKENS = ("<s_a_{}>", "<s_b_{}>", "<s_c_{}>")


def sid_token_ids(
    tokenizer: Any, sids: Any, token_formats: Sequence[str] = ONEREC_SID_TOKENS
) -> np.ndarray:
    """Return the int32 token IDs of ``[n, L]`` codebook indices, in the same shape.

    ``token_formats`` names the token at each of the ``L`` SID positions. The IDs come from
    the tokenizer, never from an offset, and an index without a token raises ``ValueError``.
    """
    length = len(token_formats)
    if len(sids) == 0:
        return np.empty((0, length), dtype=np.int32)
    wanted = f"sids must be integer codebook indices of shape [n, {length}]"
    try:
        codes = np.asarray(sids)
    except ValueError as error:
        raise ValueError(f"{wanted}; the rows differ in length") from error
    if codes.ndim != 2 or codes.shape[1] != length or codes.dtype.kind not in "iu":
        raise ValueError(f"{wanted}, got {codes.dtype} {list(codes.shape)}")
    # NumPy turns a bool listed next to integers into 0 or 1.
    if isinstance(sids, (list, tuple)) and any(
        isinstance(index, (bool, np.bool_)) for sid in sids for index in sid
    ):
        raise ValueError(f"{wanted}, got a bool")
    result = np.empty(codes.shape, dtype=np.int32)
    for position, token_format in enumerate(token_formats):
        values, inverse = np.unique(codes[:, position], return_inverse=True)
        tokens = [token_format.format(value) for value in values.tolist()]
        ids = tokenizer.convert_tokens_to_ids(tokens)
        for token, token_id in zip(tokens, ids, strict=True):
            # An unknown token can map to a valid-looking unk ID, so read the ID back.
            if token_id is None or tokenizer.convert_ids_to_tokens(token_id) != token:
                raise ValueError(
                    f"the tokenizer has no token {token!r} for SID position {position}"
                )
        result[:, position] = np.asarray(ids, dtype=np.int32)[inverse]
    return result


__all__ = ["ONEREC_SID_TOKENS", "sid_token_ids"]
