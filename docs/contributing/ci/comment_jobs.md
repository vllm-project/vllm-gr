# Run one Buildkite job from a PR comment

An authorized maintainer can post one line, for example
`/ci-cuda l3-gpu-engine-entrypoint-startup` or `/ci-npu npu-decode-benchmark`.
Use the exact case-sensitive command key in a Ready, Merge or Nightly file
on main. Groups, ambiguous keys, extra test dependencies and conditions
are unsupported. A run builds only that platform's image and executes one
command with its usual hardware, timeout, retries and artifacts.

## Operator setup

Create **two separate pipelines** named `vllm-gr-cuda-comment` and
`vllm-gr-npu-comment`. Keep the existing full pipeline and its required
status unchanged. Enable commit statuses on the new pipelines with
distinct contexts `buildkite/vllm-gr-cuda-comment` and
`buildkite/vllm-gr-npu-comment`. Neither belongs in the required checks.

1. Configure [GitHub comment triggers](https://buildkite.com/docs/pipelines/source-control/github)
   with the respective command word `/ci-cuda` or `/ci-npu` and contains
   matching. Enable [issue comments and pull requests on the webhook](https://buildkite.com/docs/pipelines/source-control/github#configure-the-github-webhook-for-issue-comments).
   Buildkite needs a pull request event to identify the branch and commit.
   After enabling these events, open a new PR or push a commit to an
   existing PR before posting its first command.
   Disable ordinary push and PR builds, merge checkouts, and skipping
   repeated builds for one commit on these two pipelines.
2. Set `GR_CI_MAINTAINER_IDS` in protected pipeline settings to a
   space-separated list of authorized numeric GitHub user IDs. The
   selector checks these in addition to Buildkite's trusted-author check.
   Use isolated agents with repository hooks disabled. Never put tokens
   in the selector or use a PR-supplied selector.
3. Run the following command in the **Buildkite Steps editor** on the
   CPU queue with Git, Python and PyYAML. Keep the command in pipeline
   settings. Fetch the protected base from the upstream repository and
   leave the working directory at the original PR checkout. Keep the
   [double dollar signs](https://buildkite.com/docs/pipelines/configure/environment-variables#runtime-variable-interpolation)
   so the shell expands `$trusted` after `mktemp` runs.

```bash
set -euo pipefail
trusted=$(mktemp -d)
git fetch --no-tags https://github.com/vllm-project/vllm-gr.git refs/heads/main
git archive FETCH_HEAD .buildkite | tar -x -C "$$trusted"
python3 -I "$$trusted/.buildkite/common/scripts/comment_job.py"
```

The selector reads the [original webhook](https://buildkite.com/docs/pipelines/configure/build-meta-data)
and matches its comment ID to `BUILDKITE_GITHUB_COMMENT_ID`. The trigger
commit must match the checkout. Both child jobs check that SHA again
before running any script from the checkout. No step resolves a moving PR branch. A missing
webhook, a changed checkout or an unrecognized command fails the
comment build. Post a fresh command after updating the PR.

Before opening access, try both commands on a test PR. Verify that each
reports only its own status on the triggering commit and that a full
build is still required. Test with an unlisted account and a conflicting
head SHA. Neither should upload test jobs.
