# GR session protocol replay

This experimental workspace exercises the fixed-width GR v2 protocol with
vLLM 0.34.0. It does not launch a server or change the Python installation.
The fixtures record the baseline GR and vLLM revisions. The Python reference
environment used the pinned A2 base image in CPU-only mode. Rust was tested
with 1.90.0.

Run from the repository root. The Rust tests need only Cargo and the checked-in
fixtures. The Python checks need GR and its matching vLLM installation.

```bash
cargo test --locked --manifest-path rust/Cargo.toml
python -m pytest -q tests/v1/engine/test_gr_session_transport_cpu.py \
  tests/v1/engine/test_engine_core_codec.py
```

For a cross-language run, generate each request from semantic input, then
decode it with the real Python GR decoder. The emitter refuses to overwrite
existing files.

```bash
set -eu
out=$(mktemp -d)
for case in tests/fixtures/gr_wire/v0.34.0/v2/*; do
  request="$out/$(basename "$case").json"
  cargo run --locked --manifest-path rust/Cargo.toml --example emit_request \
    -- "$case/input.json" "$request"
  python -m tests.helpers.gr_wire_samples verify --reference "$case" --request "$request"
done
```

To review new Python reference data, export to a fresh directory and diff it
against the matching fixture. Tests never update the references.

```bash
python -m tests.helpers.gr_wire_samples export --case 01-single --out "$out/reference"
diff -ru tests/fixtures/gr_wire/v0.34.0/v2/01-single "$out/reference"
```

## Scope

- Requests use synthetic IDs, arrival time 1.0, greedy sampling, ignored stop
  tokens and all beams returned with scores and parents. The GR-specific
  int64 ndarray replaces the native prompt token representation, so the
  encoder spells out the pinned EngineCoreRequest layout. Recheck positional
  fields and defaults on each upgrade.
- Frames exclude the ZMQ routing envelope. The first request frame is 0x0a.
  Auxiliary payload indices start at 1. The 03-aux prompts have 24 and 16
  bytes with a 16-byte threshold.
- Responses are synthetic EngineCoreOutputs containing a single terminal
  session. The decoder handles sequence rows, complete_beams_v1 columns and
  batch rejection. The expected JSON uses Python's materialized sequence form.
- Dynamic widths, SID rendering, live transport, cancellation and HTTP
  dispatch remain outside this prototype. Keep the production Python frontend
  enabled while those paths are unverified.
