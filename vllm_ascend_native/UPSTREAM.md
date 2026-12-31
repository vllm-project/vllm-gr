# Tracking vLLM-Ascend changes

Use the original paths under `vllm_ascend/` for files tracked verbatim.
For future updates, commit upstream changes separately from local GR integration.
The source licenses and copyright notices are recorded in [NOTICE](../NOTICE).
The tags below identify code provenance. See [README.md](README.md) for
the runtime stack.

## Tracked file

[device/hardware.py](device/hardware.py) is the Apache-2.0 hardware
identification helper from
[vLLM-Ascend](https://github.com/vllm-project/vllm-ascend). Its upstream path
is `vllm_ascend/device/hardware.py`. The local file retains the upstream
copyright headers and has no content changes.

| Revision | Commit | Git blob |
| --- | --- | --- |
| [v0.34.0rc1](https://github.com/vllm-project/vllm-ascend/blob/f76408ca5744871adfe43a15a31a458d973b45fd/vllm_ascend/device/hardware.py) | `f76408ca5744871adfe43a15a31a458d973b45fd` | `d58a2199cfe581e8f9e07f604c577e73bf178a17` |
| [#25747 head](https://github.com/vllm-project/vllm-ascend/blob/01e7e64db6bb6b55723530edd54c6e073999845b/vllm_ascend/device/hardware.py) | `01e7e64db6bb6b55723530edd54c6e073999845b` | `36e30cb094c829affa55ecd15d0955c49f86eacb` |

[Upstream #25747](https://github.com/vllm-project/vllm-ascend/pull/25747)
added A6 identification. The [local capability policy](runtime/soc.py)
uses the helper to identify the device and admits only A2 and A5.
The update leaves GR scheduling and output handling unchanged.

### Reproduce the update

From the GR repository root, set `UPSTREAM` to a local vLLM-Ascend checkout
containing the three commits below. Replay the hardware file change on a
temporary copy of the tagged file. The only mapping replaces the upstream
package prefix with `vllm_ascend_native/`.

```bash
set -e
trial=$(mktemp -d)
base=f76408ca5744871adfe43a15a31a458d973b45fd
parent=2a2dbede8683dbc70e1d64dc76d19d866e02ca90
head=01e7e64db6bb6b55723530edd54c6e073999845b
src=vllm_ascend/device/hardware.py
dst=vllm_ascend_native/device/hardware.py
mkdir -p "$trial/vllm_ascend_native/device"
git -C "$UPSTREAM" --no-pager show "$base:$src" > "$trial/$dst"
git -C "$UPSTREAM" --no-pager diff "$parent" "$head" -- "$src" > "$trial/hardware.patch"
git -C "$trial" apply --check -p2 --directory=vllm_ascend_native hardware.patch
git -C "$trial" apply -p2 --directory=vllm_ascend_native hardware.patch
test "$(git hash-object "$trial/$dst")" = "$(git -C "$UPSTREAM" rev-parse "$head:$src")"
cmp "$trial/$dst" "$dst"
python -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin --strict-test-levels \
  tests/ascend/test_soc.py
```

The comparison checks that the behavior tests run against the exact file
produced by the patch. The tests cover A6 identification, the local device
allowlist and QKV kernel eligibility.

## Manual ports and design references

These implementations diverge from the upstream files. Review the affected
contract and port the relevant change manually. Preserve the native worker's
single-rank lifecycle and the GR adapter boundary. Upstream paths below are
relative to `vllm_ascend/`. All references use Apache-2.0.

| vLLM-Ascend reference | Local scope | Focused test in `tests/ascend/` |
| --- | --- | --- |
| Platform, worker and attention contracts at `65cfb06d` | [Platform](platform.py), [worker](worker/worker.py) and [attention](attention/backend.py) implement the single-rank vLLM contracts locally. | `test_native_contract.py`, `test_npu_attention.py` |
| `v0.30.0rc2` `ops/triton/linearnorm/split_qkv_rmsnorm_rope.py` | [QKV kernel](ops/triton/qkv_kernel.py) and [FULL graph fusion](compilation/qkv_fusion.py) cover Qwen3 full-head NeoX RoPE with head size 128. | `test_qkv_fusion.py` |
| `v0.34.0rc1` `compilation/static_kernel.py`, `compilation/acl_graph.py` | [Static Kernel loading](compilation/compiler.py) and [graph capture](graph/manager.py) support opt-in static and super kernels. | `test_engine_shutdown.py`, `test_acl_graph.py` |
| `v0.34.0rc1` `ops/triton/rope.py` | [Rotary embedding](ops/layers.py) requires full RoPE and uses the native fallback when K is absent. | `test_layers.py` |
