# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host-only checks shared by the installed MLU Beam lifecycle probe and its tests."""

from collections import Counter
from math import isfinite

SCORE_TOLERANCE = 0.05


def check_online_paths(paths, expected, result_width, label):
    count = len(expected) if result_width is None else min(len(expected), result_width)
    assert len(paths) == len(set(paths)) == count and set(paths) <= expected, (label, paths)


def check_ranked_scores(observed, reference, label, *, tolerance=SCORE_TOLERANCE):
    assert observed["paths"] == reference["paths"], (label, observed, reference)
    scores, targets = observed["scores"], reference["scores"]
    assert len(scores) == len(targets) == len(observed["paths"]), (label, observed, reference)
    assert all(
        isfinite(score) and isfinite(target) for score, target in zip(scores, targets, strict=True)
    ), (
        label,
        observed,
        reference,
    )
    error = max(
        (abs(score - target) for score, target in zip(scores, targets, strict=True)), default=0.0
    )
    assert error <= tolerance, (label, error, observed, reference)
    return error


def check_cold_warm_scores(cold, warm, label, *, prompt_length, block_size, tolerance):
    cached_tokens = (prompt_length - 1) // block_size * block_size
    expected_cold = {"scheduled_tokens": prompt_length, "cached_tokens": 0}
    expected_warm = {
        "scheduled_tokens": prompt_length - cached_tokens,
        "cached_tokens": cached_tokens,
    }
    assert cold["prefill"] == expected_cold, (f"{label} cold prefill", cold["prefill"])
    assert warm["prefill"] == expected_warm, (f"{label} warm prefill", warm["prefill"])
    return check_ranked_scores(warm, cold, label, tolerance=tolerance)


def check_cancellation_recovery(recovery, warm, label):
    assert recovery["prefill"] == warm["prefill"], (label, recovery, warm)
    assert recovery["paged_decode"] == warm["paged_decode"], (label, recovery, warm)
    return check_ranked_scores(recovery, warm, label)


def check_compacted_scores(compact, full, width, label):
    assert compact["prefill"] == full["prefill"], (label, compact, full)
    return check_ranked_scores(
        compact, {"paths": full["paths"][:width], "scores": full["scores"][:width]}, label
    )


def check_replay_output(replay, eager, *, paged_decode):
    assert replay["paged_decode"] == eager["paged_decode"] == paged_decode, (replay, eager)
    assert eager["graph"] == {"captured": {}, "fallback": {}}, eager
    assert replay["prefill"] == eager["prefill"], (replay, eager)
    replay["eager_score_max_abs_error"] = check_ranked_scores(replay, eager, "eager replay")


def decode_replays(graph, prompt_length):
    return tuple(graph["replayed"].get(f"{prompt_length}:{suffix}", 0) for suffix in (1, 2))


def check_admission_decode_replays(before, admissions, prompt_length):
    first, second = decode_replays(before, prompt_length)
    for count, entry in enumerate(admissions, start=1):
        assert decode_replays(entry["graph"], prompt_length) == (first + count, second + count), (
            entry["case"],
            entry,
        )
    return first + len(admissions), second + len(admissions)


def check_steady_replays(before, current, prefills, *, prefill_graph):
    decode_expected = Counter(before["replayed"])
    prefill_prefixes = Counter()
    for prefill in prefills:
        scheduled = prefill["scheduled_tokens"]
        length = scheduled + prefill["cached_tokens"]
        decode_expected.update((f"{length}:1", f"{length}:2"))
        prefill_prefixes[f"{length}:{scheduled}:"] += 1
    for field in ("captures", "evictions", "fallback"):
        assert current.get(field) == before.get(field), (field, before, current)
    assert current["replayed"] == dict(decode_expected), (decode_expected, current)
    if not prefill_graph:
        return []

    previous, replay = before["prefill"], current["prefill"]
    for field in ("captures", "evictions", "fallback"):
        assert replay[field] == previous[field], (field, previous, replay)
    assert replay["replays"] == previous["replays"] + len(prefills), (previous, replay)
    prefill_expected = Counter(previous["replayed"])
    shapes = []
    for prefix, count in prefill_prefixes.items():
        matching = [
            key
            for key, total in replay["replayed"].items()
            if key.startswith(prefix) and total == prefill_expected[key] + count
        ]
        assert len(matching) == 1, (prefix, count, replay)
        (shape,) = matching
        shapes.append(shape)
        prefill_expected[shape] += count
    assert replay["replayed"] == dict(prefill_expected), (prefill_expected, replay)
    return shapes


def check_request_graph_replay(before, replay, *, prefill_graph):
    shapes = check_steady_replays(
        before, replay["graph"], [replay["prefill"]], prefill_graph=prefill_graph
    )
    if shapes:
        (replay["prefill_graph_replay_shape"],) = shapes
