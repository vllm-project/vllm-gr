# Advisory V2 review score

Use this [GR pilot](https://github.com/vllm-project/vllm-gr/issues/993) on
request after the [normal review](../SKILL.md). For AI-assisted changes,
the independent reviewer must not have authored the patch. A score never
changes review priority, CI selection, required checks or merge authority.

## Freeze the inputs

Record the target base, merge base, candidate head and the version of the
rubric and calculator used. Read the rules and run the calculator from a
trusted target checkout. Review the candidate diff, PR claims, relevant
discussion and CI for that revision. Record the SHA actually tested, including
any synthetic merge or local edits. Keep skipped and unrun checks separate.

## Rate the evidence

Decide which checks apply from the diff, claims and project contracts before
looking at the available records. Give each gap one primary dimension. Cite
the source, impact and smallest remedy for each deduction. A job waiting in
the queue costs no points.

| Dimension | Weight | GR checks |
| --- | ---: | --- |
| Scope and intent | 15 | Match the goal, affected backends and entry points, config, docs and patch inventory. |
| Correctness and safety | 35 | Trace Beam ranking, request isolation, scheduler cleanup, stream ordering, fallbacks and upstream compatibility. |
| Validation | 25 | Verify regressions reach the change. Check CI selectors, executed assertions, skips and device coverage. |
| Claim evidence | 20 | Inspect the outputs and raw records needed to support the claims below. |
| Simplicity | 5 | Identify unnecessary copies, state, wrappers or duplicate paths. |

Use integer ratings from 0 to 10. Anchor 10 at full support, 8 at a minor
limitation, 7 at a specific bounded gap, 3 at partial support with a major
gap and 0 at no usable support or a confirmed material violation.

Count routine test coverage under Validation. For claims requiring separate
proof, follow the [worked cases](review-cases.md) and
[benchmark policy](../../../../docs/contributing/ci/benchmark_acceptance.md).
Record commands, outcomes and artifact locations. For device runs include
hardware, runtime versions, model, runner and graph mode.

- **Functional parity.** Show before/after behavior with ordered tokens,
  parent indices and cumulative scores or state transitions. For packed KV
  reorder, check the second request at a nonzero offset. Identify host mocks.
- **Graph replay.** Check each worker's replay and fallback counter deltas or
  dispatch logs for the measured phase and mode. Exclude warmup.
- **Recommendation accuracy.** Match inputs, constraints, beam width and
  device baseline. Keep OneRec per-task SID Recall@32 separate from item
  Recall and Video-100 metrics. Calibration alone cannot prove a baseline pass.
- **Performance or memory.** Recompute the comparison from repeated base/head
  samples on the same hardware, workload and settings. Record warmup and
  distinguish kernel measurements from end-to-end results.

## Calculate and report

From the trusted repository root, set `base` and `head` to the full reviewed
SHAs. The example uses ratings from the [first review of GR #1169](https://github.com/vllm-project/vllm-gr/pull/1169#pullrequestreview-6343948409).
The [calculator](../../../../tools/ci/review_score.py) uses only
reviewer inputs. It does not fetch refs, inspect evidence or post a review.

```bash
python tools/ci/review_score.py --base "$base" --head "$head" \
    --scope 10 --correctness 10 --validation 8 --claim-evidence missing --simplicity 10
```

The result is 75/100. On the [same head with paired records](https://github.com/vllm-project/vllm-gr/pull/1169#pullrequestreview-6344039186),
changing only `--claim-evidence` to `8` gives 91/100.

- Except for `--blocker`, repeating an option with a different value is an
  error. Repeating the same value does not change the score.
- Use `N/A` only outside scope. Explain the exclusion. An applicable
  `unassessed` dimension keeps its weight at zero credit and makes the total
  provisional. The upper bound gives pending dimensions full credit.
  If no dimensions apply, explain the provisional zero.
- For `--claim-evidence`, use `missing` or `wrong-run` for a confirmed omission
  or mismatch (zero). Use `inaccessible` for supplied records the reviewer
  cannot inspect (unassessed). Seek verification of the existing records first.
  If checks remain incomplete, use `--unverified-claims some` or `all` only
  with a numeric `--claim-evidence` rating. Both cap credit at 7 and `all`
  makes the score provisional.
- Use `--blocker correctness` for a confirmed reachable P0/P1 regression
  (zero correctness) or `--blocker other` for another unresolved P0/P1.
  If both apply, pass both flags in either order. The JSON `blockers` list
  records each type once. The single `blocker` field gives `correctness`
  priority whenever present.
- The [V2 calculation](https://github.com/InferMatrixLab/InferMatrixCopilot/blob/32484c8ded832f3d6d0cace9ce01dda726ac89c9/src/infermatrix_copilot/review_scoring.py)
  rounds ten times the weighted mean once, halves up. For redundant comments
  introduced in the diff, supply `--redundant-comment 'path:line reason'` once.
  Deduct one point after rounding only with positive simplicity credit.
  Preserve explanations of hardware ABI, stream ordering and patch invariants.

Report the pinned inputs, ratings and sources, applicable weight, penalty,
total, provisional reasons and next action. Recommend requesting review at
80 or above only with current, non-provisional evidence supporting the
claims and no open P0/P1. With other ratings at 10, a missing record still
yields 80 and calls for evidence. An inaccessible record yields a provisional
80-100. Neither qualifies. Authors can request help at any score.

## Recheck after a rebase or evidence update

Recheck base, head, claims and evidence before delivery. Mark a stale snapshot
with `--stale` or a materially unread diff with `--incomplete-diff`. Both yield
provisional results. Refresh the review before reporting a current score.

Compare the old and new diffs and affected callers. List **reused** results
with the original SHA and why the path, inputs and method still match. List
**checks to repeat** with the changed assumption and command. For example, a
docs-only rebase can preserve latency samples. A new runner default may
invalidate replay and timing even if the kernel is unchanged. Verify CI for
the current revision and explain each rating change.
