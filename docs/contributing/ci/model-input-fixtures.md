# Model-test input fixtures

OneRec pytest tests use session fixtures to prepare inputs on the executing runner.
Only selected tests download weights; collection and unrelated host tests do not.
Install the `dev` extra in the prepared CUDA/Ascend environment and request
the fixture from a test:

```python
def test_model_config(onerec_model):
    assert (onerec_model / "config.json").is_file()
```

The E2E suite registers these fixtures in `tests/e2e/conftest.py`.
Other suites can import the fixtures from `tests.helpers.artifact_fixtures`.

- `onerec_model` returns OneRec weights; `onerec_dataset` returns `benchmark_data`.
- `onerec_pid_constraints` and `onerec_iid_constraints` return directories with
  `catalog.json` and `triples.json`, using the existing converter/compiler tools.
  These full-mapping inputs do not replace the separate video task catalog and
  require the compiler's prepared runtime dependencies.

Fixtures return prepared paths. The cache keys include the pinned revision
or derived input identity. Use these environment variables for local inputs:

- `VLLM_GR_TEST_MODEL` for OneRec weights.
- `VLLM_GR_TEST_DATASET` for the snapshot root containing `benchmark_data/`.
- `VLLM_GR_ONEREC_DATASET_DIR` for an existing task-specific dataset when
  `VLLM_GR_TEST_DATASET` is unset. This retains the existing local layout.

Video-100 requests the model and dataset after checking the device and
baseline. It still builds its own video catalog. Both Recall gates request
the dataset and the two mapping fixtures after validating the baseline.
Recall retains its own model revision check and rejects local model paths.

Invalid explicit paths fail without fallback. Standard HF blob-cache snapshots
can be local overrides. Missing weights trigger preparation; download failures
are errors.

OneRec recipes key the cache on mapping bytes, converter/compiler source,
parameters, and builder version. The triples CLI runs as a module from this
checkout so a different installed compiler cannot populate the cache.
The output stops at tokenizer-independent
triples; a tokenizer-dependent Constraint Table must also include tokenizer
identity. Input setup runs before inference measurement.

```bash
python -m pytest -q --strict-test-levels tests/ci/test_artifact_preparation.py \
  tests/ci/test_derived_artifacts.py
```
