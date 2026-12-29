# On-demand model and data preparation

Use `ensure_model(snapshot_spec("onerec1b7"))` or `ensure_dataset` from
`tests.helpers.artifacts` inside fixtures. The registry pins reviewed Hub commits.
Set `HF_TOKEN` for gated downloads and `VLLM_GR_TEST_CACHE` to change the cache.
On a managed cache miss, preparation copies files from the standard Hugging
Face cache at the pinned commit and requests only missing files. With
`HF_HUB_OFFLINE=1`, a complete Hub snapshot suffices even on the first run.
An incomplete offline snapshot fails validation and is never published.
When repairing an entry, preparation compares staged bytes against the
previous manifest for that exact snapshot. A mismatch forces a fresh download
of the affected files at the same commit. A failed download or a second
mismatch leaves the previous entry untouched. The first successful preparation
establishes the local digests. The previous directory stays recoverable until
the final rename succeeds. If publication stops between renames, the next
caller restores the directory under the same per-key lock before validation.
An I/O or permission error reading the manifest stops preparation and leaves
the snapshot intact. Missing or malformed manifests can be rebuilt.
Pass `local_override` for a validated local input. The managed cache checks
hashes, tokenizer and weight files, and Parquet metadata under a per-key lock.
The OneRec loader samples in memory when the parent of `benchmark_data/`
contains `.gr-artifact.json`. Ordinary datasets retain their sample cache.

Local checkpoints follow vLLM's default format priority. Safetensors take
precedence over binary weights, and training files are excluded. Binary fallback
requires both the top-level safetensors glob and the index search to find no
files. Each indexed tensor must appear only in its assigned shard. Unindexed numbered
shards must form a complete zero-based or one-based set. Binary PyTorch
checkpoints are checked for file presence and size without deserializing them.
Only a safetensors index can discover nested shards. A binary index is checked
against the top-level files selected by the loader.
For `ensure_derived` include source files, parameters and builder version.
The staging directory must remain a real directory. Managed outputs must be
regular files with no symbolic or hard links.
Local overrides can use Hub snapshot links. Input keys, paths, file contents
and JSON-normalized parameters are checked again after taking the cache lock
and after building.
HTTP retries and authentication use the Hub SDK defaults.
