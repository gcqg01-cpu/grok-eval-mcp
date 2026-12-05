"""Report comparison, regression detection, and diff rendering for grok-eval-mcp."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class ReportDiffError(ValueError):
    """Raised when evaluation report JSON is malformed or incompatible for diffing."""


def _req_str(data: dict[str, Any], key: str, label: str) -> str:
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ReportDiffError(f"{label}: field '{key}' must be a non-empty string")
    return val.strip()


def _check_num(val: Any, name: str, *, optional: bool = False) -> float | None:
    if val is None and optional:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ReportDiffError(f"{name} must be a number")
    num = float(val)
    if not math.isfinite(num) or num < 0:
        raise ReportDiffError(f"{name} must be a finite non-negative number")
    return num


def _req_num(data: dict[str, Any], key: str, label: str) -> float:
    if key not in data:
        raise ReportDiffError(f"{label}: missing required field '{key}'")
    return float(_check_num(data[key], f"{label}: field '{key}'"))  # type: ignore[arg-type]


def _req_int(data: dict[str, Any], key: str, label: str) -> int:
    if key not in data:
        raise ReportDiffError(f"{label}: missing required field '{key}'")
    val = data[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ReportDiffError(f"{label}: field '{key}' must be a non-negative integer")
    return val


def validate_report_payload(data: Any, *, label: str = "report") -> dict[str, Any]:
    """Strictly validate a SuiteReport JSON payload before diffing."""
    if not isinstance(data, dict):
        raise ReportDiffError(f"{label}: root JSON value must be an object")

    suite_name = _req_str(data, "suite_name", label)
    model = _req_str(data, "model", label)
    mode_raw = data.get("mode", "unknown")
    if not isinstance(mode_raw, str) or not mode_raw.strip():
        raise ReportDiffError(f"{label}: field 'mode' must be a non-empty string")

    pass_rate = _req_num(data, "pass_rate", label)
    if pass_rate > 1.0:
        raise ReportDiffError(f"{label}: field 'pass_rate' must be between 0.0 and 1.0")
    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        raise ReportDiffError(f"{label}: field 'results' must be a list")

    validated_results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw_results):
        elabel = f"{label}.results[{idx}]"
        if not isinstance(entry, dict):
            raise ReportDiffError(f"{elabel}: case entry must be an object")
        cid = _req_str(entry, "case_id", elabel)
        if cid in seen_ids:
            raise ReportDiffError(f"{label}: duplicate case_id '{cid}'")
        seen_ids.add(cid)
        passed = entry.get("passed")
        if not isinstance(passed, bool):
            raise ReportDiffError(f"{elabel}: field 'passed' must be a boolean")
        failures_raw = entry.get("failures", [])
        if not isinstance(failures_raw, list) or not all(isinstance(f, str) for f in failures_raw):
            raise ReportDiffError(f"{elabel}: field 'failures' must be a list of strings")
        validated_results.append({
            "case_id": cid,
            "passed": passed,
            "latency_ms": _req_num(entry, "latency_ms", elabel),
            "ttft_ms": _check_num(entry.get("ttft_ms"), f"{elabel}: field 'ttft_ms'", optional=True),
            "failures": list(failures_raw),
        })

    return {
        "suite_name": suite_name, "model": model, "mode": mode_raw.strip(),
        "pass_rate": pass_rate,
        "p50_latency_ms": _req_num(data, "p50_latency_ms", label),
        "p95_latency_ms": _req_num(data, "p95_latency_ms", label),
        "p50_ttft_ms": _check_num(data.get("p50_ttft_ms"), f"{label}: field 'p50_ttft_ms'", optional=True),
        "p95_ttft_ms": _check_num(data.get("p95_ttft_ms"), f"{label}: field 'p95_ttft_ms'", optional=True),
        "total_tokens": _req_int(data, "total_tokens", label),
        "estimated_cost_usd": _req_num(data, "estimated_cost_usd", label),
        "results": validated_results,
    }


def load_report_json(path: str | Path) -> dict[str, Any]:
    """Load and validate an evaluation report JSON file."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise ReportDiffError(f"Report file not found: {file_path}")
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportDiffError(f"Invalid JSON report '{file_path}': {exc}") from exc
    return validate_report_payload(data, label=str(file_path))


@dataclass
class CaseDiff:
    """Per-case comparison between baseline and candidate evaluation runs."""

    case_id: str
    status: str
    baseline_passed: bool | None
    candidate_passed: bool | None
    baseline_latency_ms: float | None
    candidate_latency_ms: float | None
    latency_delta_ms: float | None
    baseline_ttft_ms: float | None = None
    candidate_ttft_ms: float | None = None
    ttft_delta_ms: float | None = None
    baseline_failures: list[str] = field(default_factory=list)
    candidate_failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunDiff:
    """Structured comparison between a baseline and candidate SuiteReport."""

    baseline_suite: str
    candidate_suite: str
    suite_name_mismatch: bool
    baseline_model: str
    candidate_model: str
    baseline_mode: str
    candidate_mode: str
    pass_rate_delta: float
    passed_cases_delta: int
    failed_cases_delta: int
    p50_latency_delta_ms: float
    p95_latency_delta_ms: float
    p95_latency_change_pct: float | None
    p50_ttft_delta_ms: float | None
    p95_ttft_delta_ms: float | None
    p95_ttft_change_pct: float | None
    total_tokens_delta: int
    estimated_cost_delta_usd: float
    estimated_cost_change_pct: float | None
    regressed_cases: list[str]
    improved_cases: list[str]
    added_cases: list[str]
    removed_cases: list[str]
    case_diffs: list[CaseDiff]
    has_regression: bool
    regression_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _opt_delta(base: float | None, cand: float | None, digits: int = 2) -> float | None:
    return None if base is None or cand is None else round(cand - base, digits)


def _pct_change(baseline: float | None, candidate: float | None) -> float | None:
    if baseline is None or candidate is None:
        return None
    if baseline == 0:
        return 0.0 if candidate == 0 else None
    return round(((candidate - baseline) / baseline) * 100.0, 2)


def _check_pct_regression(
    label: str, base: float | None, cand: float | None, pct: float | None, limit: float | None, reasons: list[str]
) -> None:
    if limit is None or base is None or cand is None:
        return
    if base == 0:
        if cand > 0:
            reasons.append(f"{label} increased from 0 to {cand:.6g} (limit {limit:.2f}%)")
    elif pct is not None and pct > limit:
        reasons.append(f"{label} regressed by +{pct:.2f}% (limit {limit:.2f}%)")


def diff_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    allow_suite_mismatch: bool = False,
    max_latency_regression_pct: float | None = None,
    max_ttft_regression_pct: float | None = None,
    max_cost_regression_pct: float | None = None,
) -> RunDiff:
    """Compare baseline and candidate report dictionaries and detect regressions."""
    base = validate_report_payload(baseline, label="baseline")
    cand = validate_report_payload(candidate, label="candidate")

    lat_limit = _check_num(max_latency_regression_pct, "Threshold 'max_latency_regression_pct'", optional=True)
    ttft_limit = _check_num(max_ttft_regression_pct, "Threshold 'max_ttft_regression_pct'", optional=True)
    cost_limit = _check_num(max_cost_regression_pct, "Threshold 'max_cost_regression_pct'", optional=True)

    suite_mismatch = base["suite_name"] != cand["suite_name"]
    if suite_mismatch and not allow_suite_mismatch:
        raise ReportDiffError(
            f"Suite name mismatch: baseline '{base['suite_name']}' vs candidate "
            f"'{cand['suite_name']}' (pass allow_suite_mismatch=True to override)"
        )

    base_map = {r["case_id"]: r for r in base["results"]}
    cand_map = {r["case_id"]: r for r in cand["results"]}
    ordered_ids = list(base_map) + [cid for cid in cand_map if cid not in base_map]

    regressed, improved, added, removed = [], [], [], []
    case_diffs: list[CaseDiff] = []

    for cid in ordered_ids:
        b, c = base_map.get(cid), cand_map.get(cid)
        if b is None and c is not None:
            added.append(cid)
            status = "added"
        elif b is not None and c is None:
            removed.append(cid)
            status = "removed"
        else:
            assert b is not None and c is not None
            if b["passed"] and not c["passed"]:
                status = "regressed"
                regressed.append(cid)
            elif not b["passed"] and c["passed"]:
                status = "improved"
                improved.append(cid)
            else:
                status = "unchanged_pass" if c["passed"] else "unchanged_fail"
        b_lat = b["latency_ms"] if b else None
        c_lat = c["latency_ms"] if c else None
        b_ttft = b["ttft_ms"] if b else None
        c_ttft = c["ttft_ms"] if c else None
        case_diffs.append(
            CaseDiff(
                cid, status, b["passed"] if b else None, c["passed"] if c else None,
                b_lat, c_lat, _opt_delta(b_lat, c_lat), b_ttft, c_ttft,
                _opt_delta(b_ttft, c_ttft), b["failures"] if b else [], c["failures"] if c else [],
            )
        )

    base_passed = sum(1 for r in base["results"] if r["passed"])
    cand_passed = sum(1 for r in cand["results"] if r["passed"])
    p95_lat_pct = _pct_change(base["p95_latency_ms"], cand["p95_latency_ms"])
    p95_ttft_pct = _pct_change(base["p95_ttft_ms"], cand["p95_ttft_ms"])
    cost_pct = _pct_change(base["estimated_cost_usd"], cand["estimated_cost_usd"])

    reasons: list[str] = []
    if regressed:
        reasons.append(f"{len(regressed)} case(s) regressed: {', '.join(regressed)}")
    _check_pct_regression("p95_latency_ms", base["p95_latency_ms"], cand["p95_latency_ms"], p95_lat_pct, lat_limit, reasons)
    _check_pct_regression("p95_ttft_ms", base["p95_ttft_ms"], cand["p95_ttft_ms"], p95_ttft_pct, ttft_limit, reasons)
    _check_pct_regression("estimated_cost_usd", base["estimated_cost_usd"], cand["estimated_cost_usd"], cost_pct, cost_limit, reasons)

    return RunDiff(
        baseline_suite=base["suite_name"], candidate_suite=cand["suite_name"],
        suite_name_mismatch=suite_mismatch,
        baseline_model=base["model"], candidate_model=cand["model"],
        baseline_mode=base["mode"], candidate_mode=cand["mode"],
        pass_rate_delta=round(cand["pass_rate"] - base["pass_rate"], 4),
        passed_cases_delta=cand_passed - base_passed,
        failed_cases_delta=(len(cand["results"]) - cand_passed) - (len(base["results"]) - base_passed),
        p50_latency_delta_ms=round(cand["p50_latency_ms"] - base["p50_latency_ms"], 2),
        p95_latency_delta_ms=round(cand["p95_latency_ms"] - base["p95_latency_ms"], 2),
        p95_latency_change_pct=p95_lat_pct,
        p50_ttft_delta_ms=_opt_delta(base["p50_ttft_ms"], cand["p50_ttft_ms"]),
        p95_ttft_delta_ms=_opt_delta(base["p95_ttft_ms"], cand["p95_ttft_ms"]),
        p95_ttft_change_pct=p95_ttft_pct,
        total_tokens_delta=cand["total_tokens"] - base["total_tokens"],
        estimated_cost_delta_usd=round(cand["estimated_cost_usd"] - base["estimated_cost_usd"], 8),
        estimated_cost_change_pct=cost_pct,
        regressed_cases=regressed, improved_cases=improved,
        added_cases=added, removed_cases=removed,
        case_diffs=case_diffs, has_regression=bool(reasons), regression_reasons=reasons,
    )


def _fmt(value: float | None, suffix: str = "", digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:+.{digits}f}{suffix}"


def render_diff_terminal(diff: RunDiff) -> str:
    """Render a compact human-readable diff summary for CLI output."""
    verdict = "REGRESSION DETECTED" if diff.has_regression else "NO REGRESSION"
    lat_pct = f" ({diff.p95_latency_change_pct:+.1f}%)" if diff.p95_latency_change_pct is not None else ""
    cost_pct = f" ({diff.estimated_cost_change_pct:+.1f}%)" if diff.estimated_cost_change_pct is not None else ""
    lines = [
        f"Diff: {diff.baseline_suite} ({diff.baseline_model}) -> {diff.candidate_suite} ({diff.candidate_model}) [{verdict}]",
        f"Pass rate delta: {diff.pass_rate_delta * 100:+.1f}% (passed {diff.passed_cases_delta:+d}, failed {diff.failed_cases_delta:+d})",
        f"Latency delta: p50 {_fmt(diff.p50_latency_delta_ms, 'ms')} | p95 {_fmt(diff.p95_latency_delta_ms, 'ms')}{lat_pct}",
    ]
    if diff.p50_ttft_delta_ms is not None or diff.p95_ttft_delta_ms is not None:
        ttft_pct = f" ({diff.p95_ttft_change_pct:+.1f}%)" if diff.p95_ttft_change_pct is not None else ""
        lines.append(f"TTFT delta: p50 {_fmt(diff.p50_ttft_delta_ms, 'ms')} | p95 {_fmt(diff.p95_ttft_delta_ms, 'ms')}{ttft_pct}")
    lines.append(f"Tokens delta: {diff.total_tokens_delta:+d} | Cost delta: ${diff.estimated_cost_delta_usd:+.6f}{cost_pct}")
    lines.append(
        f"Cases: regressed={len(diff.regressed_cases)} improved={len(diff.improved_cases)} "
        f"added={len(diff.added_cases)} removed={len(diff.removed_cases)}"
    )
    lines.extend(f"  ! {reason}" for reason in diff.regression_reasons)
    for cd in diff.case_diffs:
        ttft_seg = f", ttft {_fmt(cd.ttft_delta_ms, 'ms')}" if cd.ttft_delta_ms is not None else ""
        lines.append(f"  [{cd.status.upper()}] {cd.case_id} (lat {_fmt(cd.latency_delta_ms, 'ms')}{ttft_seg})")
    return "\n".join(lines)


def render_diff_markdown(diff: RunDiff) -> str:
    """Render a Markdown regression report suitable for PR comments and CI artifacts."""
    verdict = "REGRESSION DETECTED" if diff.has_regression else "CLEAN"
    lines = [
        f"# Evaluation Diff Report: {diff.baseline_suite} -> {diff.candidate_suite}",
        "",
        f"- **Verdict:** `{verdict}`",
        f"- **Models:** `{diff.baseline_model}` ({diff.baseline_mode}) -> `{diff.candidate_model}` ({diff.candidate_mode})",
        f"- **Pass Rate Delta:** `{diff.pass_rate_delta * 100:+.1f}%` (passed `{diff.passed_cases_delta:+d}`, failed `{diff.failed_cases_delta:+d}`)",
        f"- **Latency Delta:** p50 `{_fmt(diff.p50_latency_delta_ms, ' ms')}` | p95 `{_fmt(diff.p95_latency_delta_ms, ' ms')}` ({_fmt(diff.p95_latency_change_pct, '%')})",
    ]
    if diff.p50_ttft_delta_ms is not None or diff.p95_ttft_delta_ms is not None:
        lines.append(f"- **TTFT Delta:** p50 `{_fmt(diff.p50_ttft_delta_ms, ' ms')}` | p95 `{_fmt(diff.p95_ttft_delta_ms, ' ms')}` ({_fmt(diff.p95_ttft_change_pct, '%')})")
    lines.append(f"- **Tokens / Cost Delta:** `{diff.total_tokens_delta:+d}` tokens | `${diff.estimated_cost_delta_usd:+.6f}` ({_fmt(diff.estimated_cost_change_pct, '%')})")
    lines.append("")
    if diff.regression_reasons:
        lines.append("## Regression Reasons")
        lines.extend(f"- {reason}" for reason in diff.regression_reasons)
        lines.append("")
    lines.extend(["| Case ID | Change | Latency Delta (ms) | TTFT Delta (ms) |", "| :--- | :--- | ---: | ---: |"])
    for cd in diff.case_diffs:
        lines.append(f"| `{cd.case_id}` | {cd.status} | {_fmt(cd.latency_delta_ms)} | {_fmt(cd.ttft_delta_ms)} |")
    lines.append("")
    return "\n".join(lines)
