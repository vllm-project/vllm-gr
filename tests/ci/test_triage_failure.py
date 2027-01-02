# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Replay the CI inspection skill without network, a model or a device."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from tests.helpers.paths import REPO_ROOT
from tools.ci import job_diagnostics
from tools.ci.triage_failure import main, report

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def case() -> dict[str, Any]:
    # Exercise the actual contributor example so the guide cannot drift from the CLI.
    guide = REPO_ROOT / ".agents/skills/vllm-gr-ci-inspection/SKILL.md"
    example = guide.read_text(encoding="utf-8").split("```json\n")[1].split("```")[0]
    data: dict[str, Any] = json.loads(example)
    return data


def candidate(case: dict[str, Any]) -> dict[str, Any]:
    return {key: case[key] for key in ("test", "platform", "config", "signature")}


def test_finished_artifact(
    case: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    attempt = case.pop("attempt")
    attempt["job"] = attempt["url"].split("#")[1]
    Path("case.json").write_text(json.dumps(case), encoding="utf-8")
    Path("finished.json").write_text(json.dumps(attempt), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv", ["triage_failure.py", "case.json", "--attempt", "finished.json"]
    )
    main()
    assert attempt["url"] in capsys.readouterr().out
    missing_sha = dict(attempt, commit=None)
    Path("finished.json").write_text(json.dumps(missing_sha), encoding="utf-8")
    main()
    assert capsys.readouterr().out.startswith("Triage only")
    attempt["job"] = "different-attempt"
    Path("finished.json").write_text(json.dumps(attempt), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not capsys.readouterr().out


@pytest.mark.parametrize("missing", ["BUILDKITE_STEP_KEY", "BUILDKITE_BUILD_URL"])  # type: ignore[misc]
def test_incomplete_buildkite_artifact_blocks_both_drafts(
    case: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    missing: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    attempt = case.pop("attempt")
    build, job = attempt["url"].split("#")
    monkeypatch.setenv("BUILDKITE_JOB_ID", job)
    monkeypatch.setenv("BUILDKITE_COMMIT", attempt["commit"])
    monkeypatch.setenv("BUILDKITE_BUILD_URL", build)
    monkeypatch.setenv("BUILDKITE_STEP_KEY", attempt["step"])
    monkeypatch.delenv(missing)
    monkeypatch.setattr(job_diagnostics, "agent", Mock(return_value=0))
    monkeypatch.setattr(
        job_diagnostics.subprocess, "Popen", Mock(return_value=Mock(wait=lambda: 1))
    )
    assert job_diagnostics.run_command("simulated failure") == 1

    artifact = f"ci-diagnostics/{job}/finished.json"
    monkeypatch.setattr("sys.argv", ["triage_failure.py", "case.json", "--attempt", artifact])
    for issues in ([], [dict(candidate(case), number=1185, jobs=[])]):
        case["issues"] = issues
        Path("case.json").write_text(json.dumps(case), encoding="utf-8")
        main()
        output = capsys.readouterr().out
        assert output.startswith("Triage only")
        assert "draft" not in output.lower()


def test_drop_process_address_but_preserve_error_code(case: dict[str, Any]) -> None:
    case["signature"] = "RuntimeError: 0xabcdef12 at 0x00000012"
    issue = dict(
        candidate(case), number=7, jobs=[], signature="RuntimeError: 0xabcdef12 at 0x00000034"
    )
    case["issues"] = [issue]
    assert "Comment draft for #7" in report(case)
    issue["signature"] = "RuntimeError: 0xabcdef13 at 0x00000012"
    assert "[Bug]" in report(case)


def test_replay_excludes_parent_with_different_prefill(case: dict[str, Any]) -> None:
    (parent,) = case["history"]
    assert parent["commit"] == "e7f59a4e"
    assert case["attempt"]["step"] == "l4-npu-onerec-v1-graph-shape"
    shared = case["config"].split(", Prefill ")[0]
    assert parent["config"].split(", Prefill ")[0] == shared
    for detail in ("OneRec-1.7B", "FP16", "AscendGRModelRunner", "xLLM"):
        assert detail in shared
    assert parent["config"] != case["config"]
    assert "Last comparable pass: unavailable" in report(case)
    # Changing only the Prefill settings makes the passing parent comparable.
    parent["config"] = case["config"]
    assert "Last comparable pass: e7f59a4e" in report(case)


def test_regression_uses_latest_comparable_pass(case: dict[str, Any]) -> None:
    run = dict(candidate(case), outcome="passed")
    case["history"] = [
        dict(run, commit="aaaaaaa", config="different graph settings"),
        dict(run, commit="bbbbbbb", outcome="skipped"),
        dict(run, commit="ccccccc"),
        dict(run, commit="ddddddd"),
    ]
    case["attempt"]["category"] = "raw output must stay private"
    draft = report(case)
    assert "[Bug]: Ascend" in draft
    assert "Last comparable pass: ccccccc" in draft
    assert "raw output" not in draft
    for key in ("test", "signature", "environment", "expected", "observed", "reproduce"):
        assert case[key] in draft
    assert case["attempt"]["url"] in draft
    assert case["attempt"]["commit"] in draft
    assert "maintainer confirmation" in draft


def test_duplicate_and_already_reported_job(case: dict[str, Any]) -> None:
    issue = dict(candidate(case), number=1185)
    case["issues"] = [issue]
    assert report(case).startswith("Triage only")
    issue["jobs"] = "unknown"
    assert report(case).startswith("Triage only")
    issue["jobs"] = ["invalid job URL"]
    assert report(case).startswith("Triage only")
    issue["jobs"] = []
    comment = report(case)
    assert "Comment draft for #1185" in comment
    assert case["attempt"]["url"] in comment
    assert "[Bug]" not in comment
    issue["jobs"] = [case["attempt"]["url"]]
    assert report(case).startswith("Already recorded")


@pytest.mark.parametrize("state", ["open", "closed"])  # type: ignore[misc]
def test_conflicts_take_priority_over_recorded_job(case: dict[str, Any], state: str) -> None:
    recorded = dict(candidate(case), number=1, jobs=[case["attempt"]["url"]])
    other = dict(candidate(case), number=2, jobs=[], state=state)
    result = report({**case, "issues": [recorded, other]})
    assert result.startswith("Triage only")
    assert report({**case, "issues": [other, recorded]}) == result


def test_missing_attempt_fields_block_both_drafts(case: dict[str, Any]) -> None:
    match = dict(candidate(case), number=1185, jobs=[])
    attempt = case.pop("attempt")
    for issues in ([], [match]):
        case["issues"] = issues
        assert report(case).startswith("Triage only")
        for key in ("commit", "url", "step", "exit_status"):
            partial = attempt.copy()
            del partial[key]
            assert report({**case, "attempt": partial}).startswith("Triage only")
            for value in (None, " "):
                partial[key] = value
                assert report({**case, "attempt": partial}).startswith("Triage only")


@pytest.mark.parametrize("matching", [False, True], ids=["issue", "comment"])  # type: ignore[misc]
def test_inline_job_fragment_stays_in_triage(
    case: dict[str, Any],
    tmp_path: Path,
    matching: bool,
) -> None:
    case["issues"] = [dict(candidate(case), number=1185, jobs=[])] if matching else []
    attempt = case["attempt"]
    job = attempt["url"].split("#")[1]
    attempt["url"] = f"#{job}"
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "tools/ci/triage_failure.py", str(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "Triage only: missing build URL."
    assert not result.stderr
    attempt["job"] = "different-job"
    with pytest.raises(ValueError, match="diagnostic job and link disagree"):
        report(case)


@pytest.mark.parametrize("device", ["cuda", "npu"])  # type: ignore[misc]
def test_comment_job_pipelines(case: dict[str, Any], device: str) -> None:
    attempt = case["attempt"]
    url = attempt["url"].replace("vllm-gr/", f"vllm-gr-{device}-comment/")
    attempt["url"] = url
    assert url in report(case)
    attempt["url"] = url.replace("-comment/", "-other/")
    with pytest.raises(ValueError, match="invalid revision or job link"):
        report(case)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("key", "other"),
    [
        ("test", "test_other_node"),
        ("platform", "CUDA"),
        ("config", "B=8"),
        ("signature", "AssertionError: eager B=5: tokens differ, request=0"),
    ],
)
def test_near_miss_is_not_a_duplicate(case: dict[str, Any], key: str, other: str) -> None:
    case["issues"] = [{**candidate(case), "number": 42, key: other}]
    assert "[Bug]" in report(case)


def test_infra_and_incomplete_evidence_stay_in_triage(case: dict[str, Any]) -> None:
    assert report({"kind": "infrastructure"}).startswith("Triage only")
    for change in (
        {"kind": "pr-local"},
        {"reproduced": False},
        {"attempt": dict(case["attempt"], exit_status=0)},
        {"attempt": {"step": "started"}},
        {"issues": None},
        {"issues": [dict(candidate(case), number=1185, state="closed")]},
        {"issues": [dict(candidate(case), number=n, jobs=[]) for n in (1, 2)]},
    ):
        assert report({**case, **change}).startswith("Triage only")


@pytest.mark.parametrize(  # type: ignore[misc]
    "value",
    [
        "SID Recall@32 below floor, Pass@1 and Pass@32 passed",
        "tests/tools/test_runtime_imports.py::test_hub_download_apis[hf_hub_download]",
        "HF_HUB_OFFLINE=1",
        "AssertionError: token=42, eos_token=2, max_token=32",
        "CUDA / Ascend, batch 1 / 2",
        "CANN 9.2.1.0, driver 550.54.15.0",
    ],
)
def test_preserve_reviewed_evidence(case: dict[str, Any], value: str) -> None:
    assert value in report({**case, "observed": value})


@pytest.mark.parametrize(  # type: ignore[misc]
    "signature",
    [
        *[
            f"ValueError: Parsed JSON is not a dictionary: {type(json.loads(raw))}"
            for raw in ("[]", '"text"', "null", "1", "0.25", "false")
        ],
        "SystemExit: Use 'vllm <serve|bench|check-env> ... --gr'; --gr follows the command.",
        "AssertionError: illegal N=3 prefix ids=(10, 21, 32), "
        "tokens=['<s_a_9>', '<s_b_0>', '<s_c_1>']",
    ],
)
def test_preserve_angle_brackets_in_signatures(case: dict[str, Any], signature: str) -> None:
    case["signature"] = signature
    match = dict(candidate(case), number=1185, jobs=[])
    for issues, expected in (([], "[Bug]"), ([match], "Comment draft for #1185")):
        case["issues"] = issues
        draft = report(case)
        assert expected in draft
        assert signature in draft
        for extra in (
            "<script>",
            "</b>",
            "<class 'list' hidden>",
            "<class 'object'>",
            "<serve|bench|other>",
            "<s_d_1>",
            "<s_a_x>",
            "<s_a_9 hidden>",
        ):
            with pytest.raises(ValueError, match="review and sanitize signature"):
                report({**case, "signature": f"{signature} {extra}"})


@pytest.mark.parametrize(  # type: ignore[misc]
    ("original", "other"),
    [
        ("<class 'list'>", "<class 'str'>"),
        ("<class 'int'>", "<class 'bool'>"),
        ("<class 'NoneType'>", "<class 'float'>"),
        ("<s_a_9>", "<s_a_10>"),
        ("<serve|bench|check-env>", "serve|bench|check-env"),
    ],
)
def test_signature_literals_affect_matching(
    case: dict[str, Any], original: str, other: str
) -> None:
    case["signature"] = f"ValueError: unexpected {original}"
    case["issues"] = [dict(candidate(case), number=1185, jobs=[])]
    case["signature"] = f"ValueError: unexpected {other}"
    assert "[Bug]" in report(case)


def test_preserve_onerec_online_command(case: dict[str, Any]) -> None:
    command = (
        "python -m benchmarks.open_one_rec.one_rec_acc_test "
        '--endpoint /v1/completions --model "$ONEREC_MODEL" '
        "--dataset-name onerec --dataset-path ./data/benchmark_data --task-type video "
        "--n 128 --num-prompts 1000 --result-dir results/acc_test_results"
    )
    assert command in report({**case, "reproduce": command})
    for extra in ("--dataset-path /home/example/data", "--host https://internal.invalid"):
        with pytest.raises(ValueError, match="review and sanitize reproduce"):
            report({**case, "reproduce": f"{command} {extra}"})


@pytest.mark.parametrize(  # type: ignore[misc]
    ("key", "value"),
    [
        (
            "test",
            "tests/buildkite/test_buildkite_hardware.py::"
            "test_l4_upload_restores_hf_token_after_buildkite_env_merge[command]",
        ),
        ("observed", "HF_HUB_CACHE is unset"),
        ("signature", "AttributeError: 'ModelConfig' object has no attribute 'hf_text_config'"),
        ("observed", "HF_ENDPOINT is unset"),
        ("observed", "task-specific requirements"),
        ("observed", "pid_recall@32 = 0.024341269841269844"),
        ("observed", "pid_pass@1"),
        ("observed", "position1_pass@32"),
        ("observed", "recall@1"),
        ("observed", '"pid_position1_pass@128": 0.04'),
        ("observed", "Pass@16 below floor"),
        ("observed", "POST /v1/completions returned 500"),
        ("observed", "GET /v1/models returned 503"),
        ("observed", "GET /health returned 503"),
        ("observed", '--endpoint="/v1/completions"'),
        ("config", '{"prompt_token": "<|sid_begin|>"}'),
        ("config", "{'prompt_token': '<|sid_begin|>', 'num_beams': 128}"),
        ("config", 'begin_token="<|sid_begin|>"'),
        ("config", 'end_token="<|sid_end|>"'),
        ("config", "include_stop_token=False"),
        ("config", '{"eos_token": 2, "begin_token": "<|sid_begin|>"}'),
        ("config", "{'include_stop_token': False, 'max_token': 32}"),
        ("observed", 'File "tests/ci/test_example.py::test_case", line 42'),
        ("observed", "CUDA / Ascend, batch 1 / 2"),
    ],
)
def test_preserve_identifiers_and_screen_rest_of_field(
    case: dict[str, Any], key: str, value: str
) -> None:
    case[key] = value
    match = dict(candidate(case), number=1185, jobs=[])
    for issues, expected in (([], "[Bug]"), ([match], "Comment draft for #1185")):
        case["issues"] = issues
        draft = report(case)
        assert expected in draft
        assert value in draft
        for credential in ("hf_abcdefgh12345678", "HF_TOKEN=example", "sk-abcdefgh12345678"):
            with pytest.raises(ValueError, match="review and sanitize"):
                report({**case, key: f"{value} {credential}"})


@pytest.mark.parametrize(  # type: ignore[misc]
    "value",
    [
        "HF_TOKEN=example",
        "begin_token=private",
        "include_stop_token=FalseSecret",
        "HF_HUB_CACHE=/private/cache",
        "HF_TOKEN=12345",
        "hf_abcdefgh12345678",
        "HF_HUB_OFFLINE=1 hf_abcdefgh12345678",
        "token=example",
        "token=42abc",
        "Authorization: Bearer example",
        "https://internal.invalid",
        "x\n@team",
        "Recall@32 @team",
        "pass@32.example",
        "user@example.org",
        "CUDA /home/user/log",
        "/hf_hub_download/cache",
        "host 10.1.2.3",
    ],
)
def test_rejects_unsafe_evidence_without_echo(case: dict[str, Any], value: str) -> None:
    with pytest.raises(ValueError) as error:
        report({**case, "observed": value})
    assert value not in str(error.value)


@pytest.mark.parametrize("matching", [False, True], ids=["issue", "comment"])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("value", "private"),
    [
        ("pid_pass@1 @team", "@team"),
        ("recall@1 user@example.org", "user@example.org"),
        ("pid_recall@32.example", "pid_recall@32.example"),
        ("other_position1_pass@32", "other_position1_pass@32"),
        ("pid_pass@128extra", "pid_pass@128extra"),
        ("hf_text_config_private", "hf_text_config_private"),
        ("sk-hf_text_config", "sk-hf_text_config"),
        ('File "/v1/completions", line 42', "/v1/completions"),
        ("POST /v1/Completions", "/v1/Completions"),
        ("POST /v1/completions/private", "private"),
        ("POST /v1/completions?key=TEST_ONLY", "TEST_ONLY"),
        ("POST https://internal.invalid/v1/completions", "internal.invalid"),
        ("GET /health?key=TEST_ONLY", "TEST_ONLY"),
        ("GET /v1/models/private", "private"),
        ("GET /health.json", "health.json"),
        ("GET /v1/models?key=TEST_ONLY", "TEST_ONLY"),
        ("GET /health /home/example", "/home/example"),
        ('File "/v1/models", line 42', "/v1/models"),
        ("POST /health", "/health"),
        ("--endpoint /v1/completions.json", "completions.json"),
        ("--endpoint /v1/completions /home/example", "/home/example"),
        ('{"prompt_token": "TEST_ONLY"}', "TEST_ONLY"),
        ('{"prompt_token": "<|sid_end|>"}', "sid_end"),
        ('{"prompt_token": "<|SID_BEGIN|>"}', "SID_BEGIN"),
        ('{"prompt_token": "<|sid_begin|>TEST_ONLY"}', "TEST_ONLY"),
        ('{"VLLM_CI_HF_TOKEN": "TEST_ONLY"}', "TEST_ONLY"),
        ("{'VLLM_CI_HF_TOKEN': 'TEST_ONLY'}", "TEST_ONLY"),
        ('{"OPENAI_API_KEY": "TEST_ONLY"}', "TEST_ONLY"),
        ('{"HF_TOKEN": 12345}', "12345"),
        ('{"eos_token": 2, "token": "TEST_ONLY"}', "TEST_ONLY"),
        ('HF_HUB_CACHE="/home/example/cache"', "/home/example"),
        ('File "/home/example/private/model.py", line 42', "/home/example"),
        ("{'cache': '/home/example/cache'}", "/home/example"),
        (r"File 'C:\Users\example\model.py', line 42", "example"),
        ('{"cache": "C:/Users/example/cache"}', "example"),
        (r"cache='\\example\share\cache'", "example"),
    ],
)
def test_cli_rejects_unsafe_evidence_without_echo(
    case: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    matching: bool,
    value: str,
    private: str,
) -> None:
    case["observed"] = value
    case["issues"] = [dict(candidate(case), number=1185, jobs=[])] if matching else []
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["triage_failure.py", str(path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "Incomplete or unsafe case" in captured.err
    assert private not in captured.err
