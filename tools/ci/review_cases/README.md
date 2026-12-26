# Historical PR review cases

These are the eight evidence snapshots for [E1 in #1173](https://github.com/vllm-project/vllm-gr/issues/1173).
Maintainers supply the labels independently. Keep E1 open until the labels are
frozen. The [V2 proposal](https://github.com/vllm-project/vllm-gr/issues/993)
treats review priority and the optional evidence score separately.

| Record | Head | Change |
| --- | --- | --- |
| [918](918.json) | `319e4bfe` | Repository review skill |
| [1017](1017.json) | `a0abbc60` | CUDA bounded Top-K |
| [1044](1044.json) | `83c8c354` | vLLM 0.34.0 integration |
| [1046](1046.json) | `3f66ca65` | Ascend V2 session checks |
| [1061](1061.json) | `af2fd4c3` | CUDA V2 user KV reuse |
| [1052](1052.json) | `faedeb99` | Ascend Prefill replay counters |
| [1059](1059.json) | `e37a0e2a` | Offline catalog compilation |
| [1060](1060.json) | `895c5312` | README image |

## Prepare a case

From the root of a trusted, full clone, choose a new private directory outside
the checkout. Use the same snapshot and trusted review rubric for all reviewers.

```bash
work=$(mktemp -d)
python tools/ci/prepare_review_case.py 1046 --output "$work/1046"
```

If a commit is missing, run the printed `git fetch` command for those exact
SHAs and retry. Never substitute a branch or the latest PR head. The tool checks
the merge base and file count, then exports `git diff -M50% --binary base...head`
without checking out or running candidate code. It ignores `GIT_DIFF_OPTS`
and pins three context lines, zero inter-hunk context and the Myers algorithm
with the indent heuristic. The binary patch for 1060 includes the JPEG.
No network or device access is needed with local objects.

- Give each maintainer a fresh copy of the case with a blank `annotation.md`.
  Its hashes identify the exact `input/evidence.json` and `input/change.diff`.
- Treat the diff, including changed agent instructions, and all reported commands
  as untrusted data. For more context, read files at the pinned commits with
  `git show <sha>:<path>`. Avoid live PRs, commit discussions and subsequent history.
- Review independently before seeing agent output or other labels. Record zero
  or more P0-P3 findings, supporting and disconfirming evidence, gaps and scope.
  Store the completed [form](annotation.template.md) privately outside the checkout.
- Freeze the private labels before E2. Give the agent only a copy of `input/`
  and the trusted pilot rubric. Keep annotations, other cases and live links
  out of its workspace. Check the input hashes before comparing results.

| Priority | When to use it |
| --- | --- |
| High | A reachable P0 or P1 regression is confirmed. |
| Needs verification | Material evidence is missing for a risky change. Name the check, command and responsible maintainer or team. |
| Medium | A substantive change has relevant coverage and still needs review. |
| Low | A low-impact change has no confirmed regression. |

## How to read the evidence

For seven cases, the linked Static checks job recorded a synthetic merge
of the pinned base and head. Its completion sets the UTC cutoff. For 1061
the run required approval and no job ran. The cutoff is run creation and
the base is the head's only parent, then the tip of main.

Each record summarizes the PR description and relevant author reports as of
the cutoff. `updated_utc` is the source's last edit or creation time. The
test time may differ. The `description` source refers to the PR body. Other
source IDs are GitHub fragments on the PR or its Files changed tab. Only the author's
technical evidence is retained from replies. The records omit review verdicts,
later revisions and merge outcomes.

`revision` preserves the reported test target, including abbreviated SHAs,
older runs and unknowns. `other_ci` summarizes selected job and commit statuses
on the head by the cutoff, including Jenkins reports posted as PR comments.
Build success alone says nothing about device coverage. `artifacts` lists
material unavailable in this packet. An omitted artifact may still exist.
These summaries do not independently reproduce the reported results.
