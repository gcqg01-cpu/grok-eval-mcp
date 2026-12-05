"""Evaluation runner, percentile metrics, and report renderers."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

from grok_eval_mcp.client import CompletionClient, GrokClientError
from grok_eval_mcp.models import (
    CaseResult,
    EvalCase,
    EvalSuite,
    ModelPricing,
    SuiteReport,
    resolve_model_pricing,
)
from grok_eval_mcp.schema_validator import evaluate_assertions


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute a deterministic nearest-rank percentile (pct in [0, 100])."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if pct <= 0:
        return round(ordered[0], 2)
    if pct >= 100:
        return round(ordered[-1], 2)
    rank = max(1, math.ceil((pct / 100.0) * len(ordered)))
    return round(ordered[rank - 1], 2)


def _evaluate_single_case(
    case: EvalCase,
    suite: EvalSuite,
    client: CompletionClient,
    model: str,
    pricing: ModelPricing,
    *,
    stream: bool = False,
) -> CaseResult:
    try:
        resp = client.complete(
            case,
            model=model,
            suite_system_prompt=suite.system_prompt,
            default_temperature=suite.temperature,
            default_max_tokens=suite.max_tokens,
            stream=stream,
        )
    except GrokClientError as exc:
        return CaseResult(
            case_id=case.id,
            passed=False,
            latency_ms=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cost_usd=0.0,
            response_text="",
            parsed_json=None,
            failures=[f"client_error: {exc}"],
            error=str(exc),
            ttft_ms=None,
        )

    cost_usd = pricing.estimate_cost(resp.prompt_tokens, resp.completion_tokens)
    check = evaluate_assertions(
        resp.text,
        case.assertions,
        latency_ms=resp.latency_ms,
        cost_usd=cost_usd,
        ttft_ms=resp.ttft_ms,
        require_ttft_if_budgeted=True,
    )
    return CaseResult(
        case_id=case.id,
        passed=check.passed,
        latency_ms=resp.latency_ms,
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        total_tokens=resp.total_tokens,
        cost_usd=cost_usd,
        response_text=resp.text,
        parsed_json=check.parsed_json,
        failures=check.failures,
        error=None,
        ttft_ms=resp.ttft_ms,
    )


def run_suite(
    suite: EvalSuite,
    client: CompletionClient,
    *,
    model: str | None = None,
    mode: str = "mock",
    workers: int = 1,
    pricing_overrides: dict[str, ModelPricing] | None = None,
    stream: bool = False,
) -> SuiteReport:
    """Execute all cases in an EvalSuite and aggregate latency, tokens, and cost."""
    resolved_model = (model or suite.default_model).strip()
    merged_pricing = dict(suite.pricing)
    if pricing_overrides:
        merged_pricing.update(pricing_overrides)
    pricing = resolve_model_pricing(resolved_model, overrides=merged_pricing)

    max_workers = max(1, min(workers, len(suite.cases)))
    if max_workers == 1:
        results = [
            _evaluate_single_case(
                case, suite, client, resolved_model, pricing, stream=stream
            )
            for case in suite.cases
        ]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    _evaluate_single_case,
                    case,
                    suite,
                    client,
                    resolved_model,
                    pricing,
                    stream=stream,
                )
                for case in suite.cases
            ]
            results = [f.result() for f in futures]

    total_cases = len(results)
    passed_cases = sum(1 for r in results if r.passed)
    failed_cases = total_cases - passed_cases
    pass_rate = round(passed_cases / total_cases, 4) if total_cases else 0.0
    latencies = [r.latency_ms for r in results]
    ttft_values = [r.ttft_ms for r in results if r.ttft_ms is not None]
    p50_ttft_ms = percentile(ttft_values, 50) if ttft_values else None
    p95_ttft_ms = percentile(ttft_values, 95) if ttft_values else None
    total_prompt = sum(r.prompt_tokens for r in results)
    total_completion = sum(r.completion_tokens for r in results)
    total_tokens = sum(r.total_tokens for r in results)
    estimated_cost = round(sum(r.cost_usd for r in results), 8)

    return SuiteReport(
        suite_name=suite.name,
        model=resolved_model,
        mode=mode,
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        pass_rate=pass_rate,
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost,
        results=results,
        p50_ttft_ms=p50_ttft_ms,
        p95_ttft_ms=p95_ttft_ms,
    )


def render_markdown_report(report: SuiteReport) -> str:
    """Render a crisp Markdown evaluation report."""
    has_ttft = report.p50_ttft_ms is not None or any(
        r.ttft_ms is not None for r in report.results
    )
    lines = [
        f"# Evaluation Report: {report.suite_name}",
        "",
        f"- **Model:** `{report.model}` ({report.mode} mode)",
        f"- **Pass Rate:** `{report.passed_cases}/{report.total_cases}` ({report.pass_rate * 100:.1f}%)",
        f"- **Latency:** p50 `{report.p50_latency_ms:.1f} ms` | p95 `{report.p95_latency_ms:.1f} ms`",
    ]
    if has_ttft and report.p50_ttft_ms is not None and report.p95_ttft_ms is not None:
        lines.append(
            f"- **TTFT:** p50 `{report.p50_ttft_ms:.1f} ms` | p95 `{report.p95_ttft_ms:.1f} ms`"
        )
    lines.extend(
        [
            f"- **Tokens:** prompt `{report.total_prompt_tokens}` | completion `{report.total_completion_tokens}` | total `{report.total_tokens}`",
            f"- **Estimated Cost:** `${report.estimated_cost_usd:.6f}`",
            "",
        ]
    )
    if has_ttft:
        lines.extend(
            [
                "| Case ID | Status | TTFT (ms) | Latency (ms) | Tokens | Cost (USD) | Failures |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for res in report.results:
            status = "PASS" if res.passed else "FAIL"
            ttft_str = f"{res.ttft_ms:.1f}" if res.ttft_ms is not None else "-"
            failures_str = "; ".join(res.failures).replace("|", "\\|") if res.failures else "-"
            lines.append(
                f"| `{res.case_id}` | {status} | {ttft_str} | {res.latency_ms:.1f} | "
                f"{res.total_tokens} | ${res.cost_usd:.6f} | {failures_str} |"
            )
    else:
        lines.extend(
            [
                "| Case ID | Status | Latency (ms) | Tokens | Cost (USD) | Failures |",
                "| :--- | :--- | ---: | ---: | ---: | :--- |",
            ]
        )
        for res in report.results:
            status = "PASS" if res.passed else "FAIL"
            failures_str = "; ".join(res.failures).replace("|", "\\|") if res.failures else "-"
            lines.append(
                f"| `{res.case_id}` | {status} | {res.latency_ms:.1f} | "
                f"{res.total_tokens} | ${res.cost_usd:.6f} | {failures_str} |"
            )
    lines.append("")
    return "\n".join(lines)


def render_terminal_summary(report: SuiteReport) -> str:
    """Render a compact human-readable terminal summary."""
    ttft_part = ""
    if report.p50_ttft_ms is not None and report.p95_ttft_ms is not None:
        ttft_part = f" | ttft_p50={report.p50_ttft_ms:.1f}ms ttft_p95={report.p95_ttft_ms:.1f}ms"
    header = (
        f"Suite: {report.suite_name} | Model: {report.model} ({report.mode})\n"
        f"Result: {report.passed_cases}/{report.total_cases} passed "
        f"({report.pass_rate * 100:.1f}%) | "
        f"p50={report.p50_latency_ms:.1f}ms p95={report.p95_latency_ms:.1f}ms"
        f"{ttft_part} | "
        f"tokens={report.total_tokens} | est_cost=${report.estimated_cost_usd:.6f}"
    )
    rows = []
    for res in report.results:
        badge = "PASS" if res.passed else "FAIL"
        detail = "" if res.passed else f" -> {'; '.join(res.failures)}"
        ttft_prefix = f"ttft={res.ttft_ms:.1f}ms, " if res.ttft_ms is not None else ""
        rows.append(
            f"  [{badge}] {res.case_id} ({ttft_prefix}{res.latency_ms:.1f}ms, {res.total_tokens} tok){detail}"
        )
    return "\n".join([header, *rows])
