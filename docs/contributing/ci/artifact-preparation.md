# On-demand model and data preparation

Use `ensure_model(snapshot_spec("onerec1b7"))` or `ensure_dataset` from
`tests.helpers.artifacts` inside fixtures. The registry pins reviewed Hub commits.
Set `HF_TOKEN` for gated downloads and `VLLM_GR_TEST_CACHE` to change the cache.
Pass `local_override` for a validated local input. The managed cache checks
hashes, tokenizer and weight files, and Parquet metadata under a per-key lock.
For indexed checkpoints the shard type must match the index. Each safetensors
shard must contain all tensors assigned to it. Binary PyTorch checkpoints are
checked for file presence and size without deserializing them.
For `ensure_derived` include source files, parameters and builder version.
Managed outputs must contain regular files. Local overrides can use Hub
snapshot links. Input paths are checked again after taking the cache lock
and after building so a changed source cannot reuse an earlier digest.
HTTP retries and authentication use the Hub SDK defaults.
