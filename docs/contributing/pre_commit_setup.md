# Pre-commit setup and scope

Install the repository hooks, then choose the checks that cover your changes.

## Install hooks

Run these commands from the repository root in your development environment.

```bash
python -m pip install pre-commit
pre-commit install
```

The [hook configuration](../../.pre-commit-config.yaml) installs both the
`pre-commit` and `commit-msg` Git hooks.

## Choose the scope

| Command | Scope |
| --- | --- |
| `pre-commit run` | Run applicable hooks on staged files |
| `pre-commit run --all-files` | Run applicable hooks across the checkout |
| `pre-commit run HOOK_ID --files PATH` | Run the named hook for the selected path |

The regex import, CUDA API, ShellCheck, and Excalidraw PNG hooks honor the
selected file list. To check tracked shell scripts directly, run
`bash tools/pre_commit/shellcheck.sh` from the repository root.

For targeted checks, specify the hook ID. `pre-commit run --files` can trigger
`run-tests` when the hook ID is omitted. The test hook receives no filenames
and runs the full pytest suite by default, including slow tests. See
[test levels](ci/test_levels.md) and [running tests locally](ci/local_runner.md)
to select runtime tests.

If a hook changes a file, review the diff and rerun that hook.

## Documentation checks

For standalone Markdown linting, use the repository configuration explicitly.

```bash
markdownlint --config tools/pre_commit/.markdownlint.yaml README.md
```

Replace the example path in the Bash array with the Markdown files you
edited or added.

```bash
files=(docs/contributing/pre_commit_setup.md)
pre-commit run markdownlint --files "${files[@]}"
pre-commit run check-characters --files "${files[@]}"
pre-commit run typos --files "${files[@]}"
pre-commit run end-of-file-fixer --files "${files[@]}"
pre-commit run trailing-whitespace --files "${files[@]}"
pre-commit run mixed-line-ending --files "${files[@]}"
git diff --check
```

[Pre-commit CI](../../.github/workflows/pre-commit.yaml) checks all tracked files,
including filenames for deletion-only PRs. The workflow also installs
`requirements/docs.txt` and runs `python -m mkdocs build --strict`, which
validates navigation, internal links and the legacy redirect map for the
complete site. Verify changed links, anchors, and example commands as
described in the [documentation guide](docs_guide.md#checks).

## Runtime imports

Run `pre-commit run check-runtime-imports --all-files` to check direct
Python imports under `vllm_gr/`, including function-local imports. The
existing pickle and regex checks keep their own scope. Tests, examples and
download tools can prepare datasets without these library restrictions.

- Use `pybase64` for fast encoding and decoding in the runtime.
- Use `vllm.tilelang_utils` for platform-specific TileLang loading. On CUDA,
  vLLM 0.34.0 imports TileLang when the helper is imported. Keep that import
  in the code path that needs TileLang.
- Use `vllm.triton_utils` in shared modules. Direct Triton imports are
  confined to `ops/cuda/` and the individual kernels listed in
  [the hook](../../tools/pre_commit/check_runtime_imports.py). These kernels
  rely on the device's Triton distribution, including Triton-Ascend.
- Keep Hub access behind vLLM's repository helpers or outside the runtime
  so model downloads share the runtime's cache and request policy.
  The hook checks direct imports of the names in `HUB_APIS` and wildcard
  imports from `huggingface_hub` and its submodules. Other Hub symbols are
  allowed. This static import check does not trace attribute calls or
  dynamic imports.

## Mypy coverage

The default group checks Python source and stubs under `vllm_gr/` with
`check_untyped_defs` and `follow_imports = "silent"`. The checker uses
annotations from imports while reporting diagnostics for its explicit inputs.
The regeneration hook checks the generated gRPC bindings. Test helpers and
the CUDA and Ascend worker contracts use `follow_imports = "skip"` to
isolate runtime dependencies. The hook prints each group's file count.

See the [CUDA stage hooks contract](../design/module/model_runner_v2.md#cuda-stage-hooks-contract),
the [CUDA stage typing tests](../../tests/tools/test_stage_typing_gpu.py)
and the [checker routing tests](../../tests/tools/test_mypy_hook.py).

## Buildkite bootstrap compatibility

The [Static checks workflow](../../.github/workflows/pre-commit.yaml) runs
the Buildkite bootstrap script on Python 3.9 before running pre-commit on
Python 3.11. This catches import and rendering errors such as the type
annotation failure in [build 475](https://buildkite.com/vllm/vllm-gr/builds/475).
Non-draft PRs run this check regardless of the `ready` label.

To reproduce the check locally, run these commands from the repository root
in a separate Python 3.9 environment.

```bash
python -m pip install --only-binary=:all: PyYAML==6.0.3
python .buildkite/common/scripts/upload_pipeline.py .buildkite/ci-steps.yml
```

The script prints the rendered YAML without `--upload`. It needs no
Buildkite credentials or accelerators.

## Buildkite schema validation

`pre-commit run check-buildkite-schema --all-files` validates every pipeline
after expanding hardware presets, without uploading or allocating devices.
This checks structure and field types; file-reference checks remain separate.
The offline schema is vendored from `buildkite/pipeline-schema` at
`ff1565a18f36380137bbfe3888af5402d12209ec` under its adjacent MIT license.
Update the schema and license together and rerun the pipeline tests.
