# Pull request checks

Use this guide to prepare a pull request and read its checks in GitHub.

## Pull request CI

Run the relevant [local tests](local_runner.md) or
[documentation checks](../pre_commit_setup.md#documentation-checks) before
marking the PR ready for review. Include the commands, outcomes and any
checks you could not run in the PR description.

GitHub shows the checks that apply to the target branch and changed files.
The [pre-commit workflow](../../../.github/workflows/pre-commit.yaml)
runs static checks on non-draft PRs without requiring a `ready` label.
It also checks documentation: Markdown, YAML, spelling, allowed characters,
filenames, line endings and whitespace. It checks all tracked files, including
documentation in mixed code changes. These checks do not require an accelerator. The
[wheel contents](../../../.github/workflows/wheel-contents.yml) and
[wheel build](../../../.github/workflows/build_wheel.yml) workflows have
their own triggers. Maintainers apply any required labels and arrange
hardware runs that need shared infrastructure.

[Buildkite](../../../.buildkite/pipeline.yml) checks the diff for PRs targeting
`main` before building CUDA or NPU CI images or uploading the `ready`,
`merge-test`, and `nightly-test` pipelines. A PR skips those steps if every
changed path is under `docs/`, ends in `.md`, or is the root `mkdocs.yml`.
Changes to `docs/design/runtime_patch_inventory.md` or
`docs/design/patch_inventory.yaml` use the usual Buildkite flow because the
CUDA `ready` pipeline checks both files for consistency.
Both paths of a rename must qualify. GitHub still runs the applicable
documentation and static checks. Buildkite runs its usual steps for mixed
changes, an unresolved diff, and pushes to `main`.

The CUDA and NPU `ready` pipelines each run a single L2 OneRec offline/online
parity case on their respective devices. Both start separate engines with
separate compile caches and compare ordered beam tokens and scores for one
prompt. The CUDA case uses constrained Beam Search with ModelRunner V2 and the
default capture batch sizes. The NPU case uses the vendor ModelRunner V2 with Ascend
graph replay. Broader OneRec coverage runs in L3 Merge.

### Buildkite nightly tests

The [CUDA nightly](../../../.buildkite/test-cuda-nightly.yml) and
[NPU nightly](../../../.buildkite/test-npu-nightly.yml) pipelines run L4
device tests by directory, with separate jobs for full-model E2E tests.
CUDA tests that inspect the in-process engine run in a separate kernel job.
The E2E jobs upload JSON results from their pytest temporary directories.

Both pipelines run on `main` builds with `NIGHTLY=1`, or non-draft PRs
targeting `main` with the `nightly-test` label. Nightly uploads depend on
their corresponding CUDA or NPU CI image build. A Buildkite schedule must
set `NIGHTLY=1` to select these pipelines.

### CPU usage charts

CUDA and NPU test steps using `mirror_hardwares` sample CPU accounting in
their command container once per second. The pipeline uploader wraps the
original command with `.buildkite/common/scripts/monitor_cpu.py`; existing
artifact patterns and scoped Hugging Face credentials are preserved. Shell
commands use `BUILDKITE_SHELL`, or Buildkite's default `/bin/bash -e -c` when
unset, empty, or whitespace-only. The wrapper does not add `pipefail`; a custom
shell configuration may explicitly enable it. Command lists retain their order and fail-fast behavior.

Plotting dependencies are declared in `requirements/ci-cpu-monitor.txt` and
installed into the standalone `/opt/vllm-gr-cpu-monitor` virtual environment in
both CI images, using `/usr/bin/python3` to match the distro `python3-venv`
package. Its interpreter runs the collector in isolated mode (`-I`),
ignoring Python path overrides for monitoring, without activating that environment
or changing the test command's `PATH`. Plotting's NumPy dependency
therefore does not replace NumPy in the CUDA/NPU inference environment.

Each job writes `cpu-metrics/<BUILDKITE_JOB_ID>/cpu.csv`, `cpu.png`, and
`summary.json`. The chart shows total, user, and system CPU cores used, plus
CPU throttling time per sample. One core means one CPU-second consumed per
wall-clock second (equivalent to 100% of one logical CPU). The summary includes
time-weighted average over all intervals, plus peak and sample P95 over complete
one-second sampling intervals, using the nearest-rank P95 definition. The final
partial interval is marked separately
in the CSV and chart. Jobs shorter than one sampling interval report null peak
and P95 values rather than treating the partial interval as a full sample.
These are container totals, including test workers and the small monitoring
overhead, rather than node totals.

Every 60 seconds, a separate publishing thread uploads a uniquely named PNG
and refreshes a collapsed, job-specific build annotation. Open the build's
Annotations tab to view the latest chart while tests run. The final chart, CSV, and summary
are available in the job's Artifacts after completion. Uploaded snapshot copies
are removed locally, and the final artifact patterns select only these three
files. Temporary snapshot copies are also removed after failed uploads;
remote snapshots remain available at the one-minute cadence. Upload or annotation
failures include captured diagnostics in the logs and do not change the test
result. Sampling continues independently while a snapshot is rendered or uploaded. If the publishing thread
does not stop within the shutdown wait, final rendering is skipped to avoid
concurrent writes; the most recent uploaded snapshot remains available.

Numeric summary tests run without matplotlib. PNG regression tests use the
isolated monitor interpreter when present, otherwise the test interpreter if
matplotlib is installed (and skip only the PNG case when neither is available).
For a dedicated local test environment, install `requirements/ci-cpu-monitor.txt`
and the pytest development dependencies before running `tests/buildkite`.

The collector supports visible cgroup v1 and v2 CPU accounting without elevated
container privileges. Mount selection prefers namespace roots over subgroup
bind mounts and does not depend on mountinfo ordering. On hybrid hierarchies,
v2 is preferred over visible v1 accounting only when its `cgroup.controllers`
lists `cpu`; otherwise v1 accounting and throttling are used.
Missing accounting disables monitoring with a log message;
it does not produce a synthetic zero-usage chart. The current L4 CPU request of
10 cores is a scheduling request, not a CPU limit or a utilization denominator.

Collection covers command execution, not pod scheduling, image pulls, checkout,
or the separate Docker Buildx image builder. Normal failures and forwarded
termination signals retain the command exit status and attempt final rendering.
A forcibly killed pod or lost node may leave only the most recently uploaded
snapshot. Cluster-side monitoring is needed for complete pod lifecycle coverage.

### CUDA L4 job credentials

The CUDA L4 preset keeps the `l4-k8s` agent queue and schedules pods onto
`vllm.ai/ci-pool: l4-isolated` with service account `l4-job`, no Kubernetes
API token, and restricted container privileges. The command container receives
`hf-readonly-token/token` as `VLLM_CI_HF_TOKEN`. The uploader exports that
value as `HF_TOKEN` when the job starts, after Buildkite merges build-level
environment variables, so a stale scheduled token cannot replace the secret.
Cluster admission must permit this alias before those jobs can start. The
token only authorizes repositories granted to that account. It does not
automatically unlock gated models. vLLM-GR has no H100 preset and its L4 jobs
do not mount a shared host Hugging Face cache. NPU presets are unchanged.

### Rerun validation

After pushing a fix, check the results for the new head commit. A rerun
tests the original run's commit. If a check needs a retry and GitHub does
not give you that option, ask a maintainer in the PR.

## Production builds

Configure a separate Buildkite pipeline for the upstream repository. Set its
entry command to
`buildkite-agent pipeline upload .buildkite/release/release-pipeline.yml`.
Disable pull request triggers and run it on trusted `main` or
`release/*` branch builds.
Use a full checkout with Git tags for version resolution. The wheel jobs
require `uv` and Python 3.12 and upload the verified CUDA and Ascend wheels,
source archives, and SHA-256 checksums as Buildkite artifacts.

The image jobs require system-installed Docker Buildx on `cpu_queue_release`
(CUDA amd64) and `arm64_cpu_queue_release` (Ascend A2 arm64). Use Buildkite
agents that support step secrets (version 3.106.0 or later). Set
`VLLM_GR_RELEASE_IMAGE_REPOSITORY` to the Docker Hub repository, such as
`docker.io/vllm/vllm-gr`, and `VLLM_GR_DOCKERHUB_USERNAME` to the Docker Hub
organization name for an organization token or the account name for a
personal token. In the pipeline's cluster, create a Buildkite secret named
`VLLM_GR_DOCKERHUB_TOKEN` with push access to that repository. Restrict access
to the release pipeline. Each image job verifies the package
checksums and installs the matching wheel using the corresponding target in
`docker/Dockerfile.release`. Images are pushed as
`<commit>-cuda-amd64` and `<commit>-npu-arm64`, with the image build metadata
retained in Buildkite. Use the existing
[CUDA](../../getting_started/installation/gpu.md) or
[Ascend](../../getting_started/installation/npu.md) runtime prerequisites when
running these images.

## Before merging

1. Review the latest diff and resolve outstanding review comments. If the PR
   head has moved since review, check the new changes.
2. Open the checks for the latest PR revision. For changes to OneRec
   thresholds, review the
   [baseline and measurements](benchmark_acceptance.md).
3. Verify that the PR meets the target branch's required checks and review requirements.

After merge, [Buildkite Merge](../../../.buildkite/ci-steps.yml) covers L3
on pushes to `main`. The CUDA and NPU nightly pipelines cover L4 using
the triggers described above. Use those runs to follow up on regressions.
See [test levels](test_levels.md#running-by-level) for device coverage and
how to reproduce a run.
