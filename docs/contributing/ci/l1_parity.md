# Compare CPU L1 coverage on CPU and L4

Start a manual Buildkite build on main at a full commit SHA with
`L1_PARITY=1`. The extra jobs share the CUDA CI image. The CPU queue must
support Kubernetes jobs with that image and the requested CPU and memory.
The CPU pod requests no GPU. The reference pod uses the existing L4 preset.
Ready and Merge continue to use their normal L4 jobs.

Leave `PYTEST_ADDOPTS` unset so both workers use only the pipeline arguments.
Each pod verifies its device and checkout, checks collection without xdist,
then runs the exact parallel pytest arguments shared by Ready and Merge.
A collection error stops qualification. Inspect that job's log for imports
requiring a driver. The comparison rejects a changed selection, incomplete
or empty results, a failed run, or any per-node outcome change.
The comparison job saves counts by pytest phase and the differing node IDs
in `l1-parity/comparison.json`. A setup skip has no `call` result. A teardown
skip preserves the test body's result, so the two cases differ even when
both workers exit successfully.

Use the checkout at the measured commit when comparing offline.
Download both `l1-parity/*.json` worker artifacts preserving their directory.
Export the matching [Buildkite build](https://buildkite.com/docs/apis/rest-api/builds#get-a-build)
with jobs as `build.json` and run the following on a trusted workstation.

```bash
python3 -m tools.ci.l1_parity compare --build-json build.json
```

The job IDs link each result to its own queue wait from `runnable_at` to
`started_at`. Without the API response, queue time is null. No API token
is required in test containers. Review queue, collection and pytest times
and the per-case comparison before proposing a queue switch. Matching
coverage alone does not switch either job.
