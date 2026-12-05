"""Tests for GrokClient security/retries, MockGrokClient, and evaluation runner."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from grok_eval_mcp.client import (
    GrokClient,
    GrokClientError,
    MockGrokClient,
    redact_secret,
    validate_base_url,
)
from grok_eval_mcp.models import AssertionSpec, EvalCase, EvalSuite, ModelPricing
from grok_eval_mcp.runner import (
    percentile,
    render_markdown_report,
    render_terminal_summary,
    run_suite,
)
from grok_eval_mcp.suite_loader import load_suite

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeHttpResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_negative_missing_api_key_raises_clean_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setenv("UNRELATED_SECRET_ENV", "do-not-leak-me")
    with pytest.raises(GrokClientError) as exc_info:
        GrokClient()
    msg = str(exc_info.value)
    assert "XAI_API_KEY" in msg
    assert "do-not-leak-me" not in msg


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://evil.example.com/v1",
        "http://api.x.ai/v1",
        "ftp://api.x.ai/v1",
        "file:///etc/passwd",
        "not-a-url",
    ],
)
def test_negative_non_https_base_url_rejected(bad_url: str) -> None:
    with pytest.raises(GrokClientError):
        validate_base_url(bad_url)

    with pytest.raises(GrokClientError):
        GrokClient(api_key="dummy-test-token", base_url=bad_url)


def test_localhost_http_allowed_only_when_explicitly_enabled() -> None:
    with pytest.raises(GrokClientError):
        validate_base_url("http://127.0.0.1:8000/v1", allow_insecure_local=False)

    assert (
        validate_base_url("http://127.0.0.1:8000/v1/", allow_insecure_local=True)
        == "http://127.0.0.1:8000/v1"
    )
    # Non-local host must STILL be rejected even with allow_insecure_local=True
    with pytest.raises(GrokClientError):
        validate_base_url("http://evil.example.com/v1", allow_insecure_local=True)


def test_grok_client_retries_on_429_and_succeeds() -> None:
    attempts = {"count": 0}
    sleeps: list[float] = []

    def fake_opener(req: Any, timeout: float = 0.0) -> _FakeHttpResponse:
        del req, timeout
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise urllib.error.HTTPError(
                url="https://api.x.ai/v1/chat/completions",
                code=429,
                msg="Too Many Requests",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "rate_limited"}'),
            )
        return _FakeHttpResponse(
            {
                "model": "grok-3",
                "choices": [{"message": {"content": '{"status": "ok"}'}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            }
        )

    client = GrokClient(
        api_key="dummy-token-value",
        max_retries=2,
        backoff_seconds=0.1,
        opener=fake_opener,
        sleep_fn=sleeps.append,
    )
    case = EvalCase(id="retry_case", prompt="Return ok JSON")
    resp = client.complete(case, model="grok-3")
    assert attempts["count"] == 2
    assert sleeps == [0.1]
    assert resp.text == '{"status": "ok"}'
    assert resp.total_tokens == 30


def test_grok_client_redacts_secret_on_http_error() -> None:
    secret_val = "dummy-secret-token-987654"

    def failing_opener(req: Any, timeout: float = 0.0) -> Any:
        del req, timeout
        body = f"Unauthorized for Bearer {secret_val} ({secret_val})".encode("utf-8")
        raise urllib.error.HTTPError(
            url="https://api.x.ai/v1/chat/completions",
            code=401,
            msg="Unauthorized",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(body),
        )

    client = GrokClient(api_key=secret_val, max_retries=0, opener=failing_opener)
    with pytest.raises(GrokClientError) as exc_info:
        client.complete(EvalCase(id="c1", prompt="hi"), model="grok-3")
    err_text = str(exc_info.value)
    assert secret_val not in err_text
    assert "[REDACTED]" in err_text
    assert "secret" not in redact_secret("Bearer my-secret-token", "my-secret-token")


def test_runner_computes_metrics_cost_and_renders_reports() -> None:
    suite = load_suite(REPO_ROOT / "examples" / "coding_assistant_suite.json")
    report = run_suite(suite, MockGrokClient(), mode="mock", workers=3)
    assert report.total_cases == 3
    assert report.passed_cases == 3
    assert report.failed_cases == 0
    assert report.pass_rate == 1.0
    assert report.p50_latency_ms == 34.5
    assert report.p95_latency_ms == 48.0
    assert report.total_tokens > 0
    assert report.estimated_cost_usd > 0.0
    assert [r.case_id for r in report.results] == [
        "pr_review_json",
        "complexity_classification",
        "git_commit_message",
    ]

    md = render_markdown_report(report)
    assert "# Evaluation Report: coding-assistant-contracts" in md
    assert "| `pr_review_json` | PASS |" in md

    term = render_terminal_summary(report)
    assert "3/3 passed (100.0%)" in term


def test_runner_budget_failure_and_custom_pricing() -> None:
    suite = EvalSuite(
        name="budget-check",
        default_model="grok-3",
        cases=[
            EvalCase(
                id="too_slow_and_costly",
                prompt="Explain something briefly.",
                assertions=AssertionSpec(max_latency_ms=50.0, max_cost_usd=0.0001),
                mock_response="Short answer",
                mock_latency_ms=120.0,
                mock_prompt_tokens=1000,
                mock_completion_tokens=1000,
            )
        ],
    )
    report = run_suite(
        suite,
        MockGrokClient(),
        mode="mock",
        workers=1,
        pricing_overrides={"grok-3": ModelPricing(input_per_1m_usd=10.0, output_per_1m_usd=20.0)},
    )
    assert report.passed_cases == 0
    assert report.failed_cases == 1
    assert report.pass_rate == 0.0
    assert any("max_latency_ms" in f for f in report.results[0].failures)
    assert any("max_cost_usd" in f for f in report.results[0].failures)
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 20.0
