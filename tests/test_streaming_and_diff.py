"""Tests for v0.2.0 SSE streaming TTFT, report diffing, and negative security counter-tests."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any, Iterator

import pytest

from grok_eval_mcp import (
    AssertionSpec,
    EvalCase,
    EvalSuite,
    ReportDiffError,
    __version__,
    diff_reports,
    evaluate_assertions,
    load_report_json,
    load_suite_from_text,
    render_diff_markdown,
    render_diff_terminal,
)
from grok_eval_mcp.cli import main as cli_main
from grok_eval_mcp.client import GrokClient, GrokClientError, MockGrokClient
from grok_eval_mcp.mcp_server import McpStdioServer
from grok_eval_mcp.runner import render_markdown_report, render_terminal_summary, run_suite
from grok_eval_mcp.suite_loader import SuiteValidationError


class _FakeClock:
    def __init__(self, ticks: list[float]) -> None:
        self._ticks = iter(ticks)
        self._last = ticks[-1]

    def __call__(self) -> float:
        try:
            self._last = next(self._ticks)
        except StopIteration:
            pass
        return self._last


class _FakeSseResponse:
    def __init__(self, lines: list[bytes | str]) -> None:
        self._lines = lines

    def __iter__(self) -> Iterator[bytes | str]:
        return iter(self._lines)

    def __enter__(self) -> "_FakeSseResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _make_report(
    *,
    suite_name: str = "demo-suite",
    model: str = "grok-3",
    mode: str = "mock",
    pass_rate: float = 1.0,
    p50_latency_ms: float = 100.0,
    p95_latency_ms: float = 150.0,
    p50_ttft_ms: float | None = 30.0,
    p95_ttft_ms: float | None = 45.0,
    total_tokens: int = 200,
    estimated_cost_usd: float = 0.002,
    results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if results is None:
        results = [
            {
                "case_id": "c1",
                "passed": True,
                "latency_ms": 100.0,
                "ttft_ms": 30.0,
                "failures": [],
            },
            {
                "case_id": "c2",
                "passed": True,
                "latency_ms": 150.0,
                "ttft_ms": 45.0,
                "failures": [],
            },
        ]
    return {
        "suite_name": suite_name,
        "model": model,
        "mode": mode,
        "total_cases": len(results),
        "passed_cases": sum(1 for r in results if r.get("passed") is True),
        "failed_cases": sum(1 for r in results if r.get("passed") is False),
        "pass_rate": pass_rate,
        "p50_latency_ms": p50_latency_ms,
        "p95_latency_ms": p95_latency_ms,
        "p50_ttft_ms": p50_ttft_ms,
        "p95_ttft_ms": p95_ttft_ms,
        "total_tokens": total_tokens,
        "estimated_cost_usd": estimated_cost_usd,
        "results": results,
    }


def _run_mcp_session(workspace: Path, requests: list[str]) -> list[dict[str, Any]]:
    server = McpStdioServer(workspace=workspace)
    in_stream = io.StringIO("\n".join(requests) + "\n")
    out_stream = io.StringIO()
    server.serve(in_stream, out_stream)
    return [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Streaming SSE & TTFT Tests
# ---------------------------------------------------------------------------


def test_grok_client_sse_streaming_ttft_and_usage() -> None:
    captured: dict[str, Any] = {}
    sse_lines: list[bytes | str] = [
        b": keep-alive comment\n",
        b"\n",
        b"event: message\n",
        b'data: {"model": "grok-3-mini", "choices": [{"delta": {"role": "assistant"}}]}\n',
        b'data: {"model": "grok-3-mini", "choices": [{"delta": {"content": ""}}]}\n',
        b'data: {"model": "grok-3-mini", "choices": [{"delta": {"content": "{\\"ok\\":"}}]}\n',
        'data: {"model": "grok-3-mini", "choices": [{"delta": {"content": " true}"}}]}\n',
        b'data: {"model": "grok-3-mini", "choices": [], "usage": {"prompt_tokens": 18, "completion_tokens": 6, "total_tokens": 24}}\n',
        b"data: [DONE]\n",
    ]

    def fake_opener(req: Any, timeout: float = 0.0) -> _FakeSseResponse:
        del timeout
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeSseResponse(sse_lines)

    # Clock ticks: start=10.000, first content delta=10.085 (85ms TTFT), end=10.250 (250ms total)
    clock = _FakeClock([10.000, 10.085, 10.250])
    client = GrokClient(api_key="dummy-stream-key", opener=fake_opener, clock=clock)
    resp = client.complete(EvalCase(id="s1", prompt="Return ok JSON"), model="grok-3", stream=True)

    assert captured["body"]["stream"] is True
    assert captured["body"]["stream_options"] == {"include_usage": True}
    assert captured["headers"]["Accept"] == "text/event-stream"
    assert captured["headers"]["User-agent"] == f"grok-eval-mcp/{__version__}"
    assert resp.text == '{"ok": true}'
    assert resp.ttft_ms == 85.0
    assert resp.latency_ms == 250.0
    assert resp.prompt_tokens == 18
    assert resp.completion_tokens == 6
    assert resp.total_tokens == 24
    assert resp.model == "grok-3-mini"


def test_negative_sse_malformed_chunk_redacts_secret() -> None:
    secret = "xai-dummy-secret-token-4242"

    def bad_sse_opener(req: Any, timeout: float = 0.0) -> _FakeSseResponse:
        del req, timeout
        return _FakeSseResponse([f"data: {{not-json Bearer {secret} {secret}\n".encode("utf-8")])

    client = GrokClient(api_key=secret, max_retries=0, opener=bad_sse_opener)
    with pytest.raises(GrokClientError) as exc_info:
        client.complete(EvalCase(id="bad_sse", prompt="hi"), model="grok-3", stream=True)
    msg = str(exc_info.value)
    assert "Malformed SSE chunk" in msg
    assert secret not in msg
    assert "[REDACTED]" in msg


def test_negative_sse_non_dict_and_empty_stream_rejected() -> None:
    client_arr = GrokClient(
        api_key="dummy-key-1234",
        max_retries=0,
        opener=lambda req, timeout=0.0: _FakeSseResponse([b"data: [1, 2, 3]\n"]),
    )
    with pytest.raises(GrokClientError, match="Malformed SSE chunk"):
        client_arr.complete(EvalCase(id="arr", prompt="hi"), model="grok-3", stream=True)

    for empty_lines in ([], [b": only comment\n", b"data: [DONE]\n"]):
        client_empty = GrokClient(
            api_key="dummy-key-1234",
            max_retries=0,
            opener=lambda req, timeout=0.0, lines=empty_lines: _FakeSseResponse(lines),
        )
        with pytest.raises(GrokClientError, match="Empty or truncated SSE stream"):
            client_empty.complete(EvalCase(id="empty", prompt="hi"), model="grok-3", stream=True)


def test_negative_sse_http_401_redacts_secret() -> None:
    secret = "xai-stream-401-secret-999"

    def failing_opener(req: Any, timeout: float = 0.0) -> Any:
        del req, timeout
        raise urllib.error.HTTPError(
            url="https://api.x.ai/v1/chat/completions",
            code=401,
            msg="Unauthorized",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(f"Invalid key Bearer {secret}".encode("utf-8")),
        )

    client = GrokClient(api_key=secret, max_retries=0, opener=failing_opener)
    with pytest.raises(GrokClientError) as exc_info:
        client.complete(EvalCase(id="auth", prompt="hi"), model="grok-3", stream=True)
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_mock_client_streaming_ttft_determinism_and_override() -> None:
    client = MockGrokClient()
    case_auto = EvalCase(id="stream_det", prompt="hi", mock_latency_ms=100.0)
    r_nostream = client.complete(case_auto, model="grok-3", stream=False)
    assert r_nostream.ttft_ms is None

    r1 = client.complete(case_auto, model="grok-3", stream=True)
    r2 = client.complete(case_auto, model="grok-3", stream=True)
    assert r1.ttft_ms is not None and r1.ttft_ms == r2.ttft_ms
    assert 5.0 <= r1.ttft_ms <= 100.0

    case_override = EvalCase(id="stream_ov", prompt="hi", mock_latency_ms=100.0, mock_ttft_ms=17.5)
    r_ov = client.complete(case_override, model="grok-3", stream=True)
    assert r_ov.ttft_ms == 17.5


def test_negative_max_ttft_anti_reward_hacking_and_validation() -> None:
    suite = EvalSuite(
        name="ttft-sla-suite",
        default_model="grok-3",
        cases=[
            EvalCase(
                id="fast_first_token",
                prompt="Say ok",
                assertions=AssertionSpec(contains=["ok"], max_ttft_ms=25.0),
                mock_response="ok",
                mock_latency_ms=80.0,
                mock_ttft_ms=15.0,
            ),
            EvalCase(
                id="slow_first_token",
                prompt="Say ok",
                assertions=AssertionSpec(contains=["ok"], max_ttft_ms=25.0),
                mock_response="ok",
                mock_latency_ms=80.0,
                mock_ttft_ms=40.0,
            ),
        ],
    )

    # Anti-reward-hacking: running with stream=False MUST fail every case with max_ttft_ms
    non_stream_report = run_suite(suite, MockGrokClient(), mode="mock", stream=False)
    assert non_stream_report.passed_cases == 0
    assert non_stream_report.p50_ttft_ms is None
    assert non_stream_report.p95_ttft_ms is None
    for res in non_stream_report.results:
        assert any("TTFT was not measured" in f for f in res.failures)
    assert "TTFT (ms)" not in render_markdown_report(non_stream_report)

    # Running with stream=True enforces max_ttft_ms accurately
    stream_report = run_suite(suite, MockGrokClient(), mode="mock", stream=True)
    assert stream_report.passed_cases == 1
    assert stream_report.failed_cases == 1
    assert stream_report.p50_ttft_ms == 15.0
    assert stream_report.p95_ttft_ms == 40.0
    assert any("exceeded budget 25.0ms" in f for f in stream_report.results[1].failures)
    md = render_markdown_report(stream_report)
    term = render_terminal_summary(stream_report)
    assert "TTFT (ms)" in md and "- **TTFT:**" in md
    assert "ttft_p50=15.0ms ttft_p95=40.0ms" in term

    # Invalid negative / NaN TTFT passed directly to evaluate_assertions
    for bad_ttft in (-1.0, float("nan"), float("inf")):
        check = evaluate_assertions("ok", AssertionSpec(max_ttft_ms=50.0), ttft_ms=bad_ttft)
        assert check.passed is False
        assert any("invalid TTFT value" in f for f in check.failures)

    # Suite loader rejects NaN/Inf/negative max_ttft_ms
    with pytest.raises(SuiteValidationError):
        load_suite_from_text(
            '{"name":"bad","cases":[{"id":"c1","prompt":"hi","assertions":{"max_ttft_ms":-5}}]}',
            "json",
        )


# ---------------------------------------------------------------------------
# Report Diffing & Regression Gate Tests
# ---------------------------------------------------------------------------


def test_diff_reports_improvements_added_removed_and_renderers() -> None:
    baseline = _make_report(
        model="grok-3",
        pass_rate=0.5,
        p50_latency_ms=120.0,
        p95_latency_ms=200.0,
        p50_ttft_ms=40.0,
        p95_ttft_ms=60.0,
        total_tokens=300,
        estimated_cost_usd=0.004,
        results=[
            {"case_id": "keep_pass", "passed": True, "latency_ms": 100.0, "ttft_ms": 30.0, "failures": []},
            {"case_id": "now_fixed", "passed": False, "latency_ms": 200.0, "ttft_ms": 60.0, "failures": ["bad"]},
            {"case_id": "old_removed", "passed": True, "latency_ms": 120.0, "ttft_ms": 40.0, "failures": []},
        ],
    )
    candidate = _make_report(
        model="grok-3-mini",
        pass_rate=1.0,
        p50_latency_ms=90.0,
        p95_latency_ms=150.0,
        p50_ttft_ms=25.0,
        p95_ttft_ms=45.0,
        total_tokens=250,
        estimated_cost_usd=0.002,
        results=[
            {"case_id": "keep_pass", "passed": True, "latency_ms": 90.0, "ttft_ms": 25.0, "failures": []},
            {"case_id": "now_fixed", "passed": True, "latency_ms": 150.0, "ttft_ms": 45.0, "failures": []},
            {"case_id": "brand_new", "passed": True, "latency_ms": 80.0, "ttft_ms": 20.0, "failures": []},
        ],
    )
    diff = diff_reports(
        baseline,
        candidate,
        max_latency_regression_pct=10.0,
        max_ttft_regression_pct=10.0,
        max_cost_regression_pct=10.0,
    )
    assert diff.has_regression is False
    assert diff.improved_cases == ["now_fixed"]
    assert diff.added_cases == ["brand_new"]
    assert diff.removed_cases == ["old_removed"]
    assert diff.regressed_cases == []
    assert diff.pass_rate_delta == 0.5
    assert diff.p95_latency_change_pct == -25.0
    assert diff.p95_ttft_change_pct == -25.0
    assert diff.estimated_cost_change_pct == -50.0

    term = render_diff_terminal(diff)
    md = render_diff_markdown(diff)
    assert "NO REGRESSION" in term and "TTFT delta:" in term
    assert "# Evaluation Diff Report:" in md and "`brand_new` | added" in md


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: "not-an-object",
        lambda d: {k: v for k, v in d.items() if k != "suite_name"},
        lambda d: {k: v for k, v in d.items() if k != "results"},
        lambda d: {**d, "pass_rate": True},
        lambda d: {**d, "total_tokens": True},
        lambda d: {**d, "p95_latency_ms": float("nan")},
        lambda d: {**d, "estimated_cost_usd": float("inf")},
        lambda d: {**d, "p50_latency_ms": -1.0},
        lambda d: {**d, "pass_rate": 1.25},
        lambda d: {**d, "p95_ttft_ms": -5.0},
        lambda d: {**d, "results": [d["results"][0], d["results"][0]]},
        lambda d: {**d, "results": [{"case_id": "x", "passed": "yes", "latency_ms": 10.0}]},
    ],
)
def test_negative_diff_rejects_malformed_reports(mutator: Any) -> None:
    bad = mutator(_make_report())
    good = _make_report()
    with pytest.raises(ReportDiffError):
        diff_reports(bad, good)


def test_negative_diff_suite_mismatch_and_thresholds() -> None:
    base = _make_report(suite_name="suite-a", p95_latency_ms=100.0, p95_ttft_ms=20.0, estimated_cost_usd=0.0)
    cand = _make_report(suite_name="suite-b", p95_latency_ms=130.0, p95_ttft_ms=30.0, estimated_cost_usd=0.001)

    with pytest.raises(ReportDiffError, match="Suite name mismatch"):
        diff_reports(base, cand)

    diff = diff_reports(
        base,
        cand,
        allow_suite_mismatch=True,
        max_latency_regression_pct=20.0,
        max_ttft_regression_pct=25.0,
        max_cost_regression_pct=10.0,
    )
    assert diff.suite_name_mismatch is True
    assert diff.has_regression is True
    joined = "\n".join(diff.regression_reasons)
    assert "p95_latency_ms" in joined
    assert "p95_ttft_ms" in joined
    assert "estimated_cost_usd" in joined


def test_cli_diff_exit_codes_and_artifacts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base_file = tmp_path / "base.json"
    cand_clean_file = tmp_path / "cand_clean.json"
    cand_reg_file = tmp_path / "cand_reg.json"
    out_md = tmp_path / "diff.md"
    out_json = tmp_path / "diff.json"

    base_file.write_text(json.dumps(_make_report()), encoding="utf-8")
    cand_clean_file.write_text(json.dumps(_make_report()), encoding="utf-8")
    cand_reg = _make_report(
        pass_rate=0.5,
        results=[
            {"case_id": "c1", "passed": True, "latency_ms": 100.0, "ttft_ms": 30.0, "failures": []},
            {"case_id": "c2", "passed": False, "latency_ms": 180.0, "ttft_ms": 55.0, "failures": ["boom"]},
        ],
    )
    cand_reg_file.write_text(json.dumps(cand_reg), encoding="utf-8")

    rc_clean = cli_main(
        [
            "diff",
            str(base_file),
            str(cand_clean_file),
            "--fail-on-regression",
            "--json",
            "--report",
            str(out_md),
            "--json-out",
            str(out_json),
        ]
    )
    assert rc_clean == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["has_regression"] is False
    assert out_md.exists() and out_json.exists()

    rc_reg = cli_main(["diff", str(base_file), str(cand_reg_file), "--fail-on-regression"])
    assert rc_reg == 1

    # Malformed file returns 1 cleanly
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{broken", encoding="utf-8")
    assert cli_main(["diff", str(bad_file), str(cand_clean_file)]) == 1
    with pytest.raises(ReportDiffError):
        load_report_json(tmp_path / "does_not_exist.json")


def test_negative_mcp_diff_eval_runs_path_traversal(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    inside = workspace / "inside.json"
    outside = tmp_path / "outside.json"
    inside.write_text(json.dumps(_make_report()), encoding="utf-8")
    outside.write_text(json.dumps(_make_report()), encoding="utf-8")

    requests = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "diff_eval_runs",
                    "arguments": {"baseline_path": "../outside.json", "candidate_path": "inside.json"},
                },
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "diff_eval_runs",
                    "arguments": {"baseline_path": "inside.json", "candidate_path": str(outside)},
                },
            }
        ),
    ]
    responses = _run_mcp_session(workspace, requests)
    assert len(responses) == 2
    for resp in responses:
        assert resp["result"]["isError"] is True
        assert "escapes workspace root" in resp["result"]["structuredContent"]["error"]
