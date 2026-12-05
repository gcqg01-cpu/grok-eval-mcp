"""JSON extraction and deterministic contract assertion evaluator."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from grok_eval_mcp.models import AssertionSpec

_FENCED_BLOCK_RE = re.compile(
    r"```(?:json)?\s*\n?(.*?)```",
    flags=re.IGNORECASE | re.DOTALL,
)


@dataclass
class ContractCheckResult:
    """Result of validating raw model text against an AssertionSpec."""

    passed: bool
    failures: list[str] = field(default_factory=list)
    parsed_json: Any = None


def extract_json(text: str) -> tuple[Any, str | None]:
    """Extract a JSON payload from raw text or a fenced ```json code block.

    Returns (parsed_value, error_message). On success, error_message is None.
    """
    stripped = text.strip()
    if not stripped:
        return None, "Response text is empty; expected valid JSON"

    # 1. Try direct JSON parse first
    try:
        return json.loads(stripped), None
    except json.JSONDecodeError:
        pass

    # 2. Try fenced ```json ... ``` or ``` ... ``` blocks
    for match in _FENCED_BLOCK_RE.finditer(stripped):
        candidate = match.group(1).strip()
        if not candidate:
            continue
        try:
            return json.loads(candidate), None
        except json.JSONDecodeError:
            continue

    # 3. Try scanning for an embedded JSON object or array using raw_decode
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch in "{[":
            try:
                value, _ = decoder.raw_decode(stripped[idx:])
                return value, None
            except json.JSONDecodeError:
                continue

    return None, "Could not extract valid JSON from response text"


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "str":
        return isinstance(value, str)
    if expected_type == "bool":
        return isinstance(value, bool)
    if expected_type == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "list":
        return isinstance(value, list)
    if expected_type == "dict":
        return isinstance(value, dict)
    return False


def _resolve_dotted_key(payload: dict[str, Any], dotted_key: str) -> tuple[bool, Any]:
    """Resolve top-level or dot-separated nested dict keys."""
    if dotted_key in payload:
        return True, payload[dotted_key]
    current: Any = payload
    for part in dotted_key.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return False, None
    return True, current


def evaluate_assertions(
    response_text: str,
    assertions: AssertionSpec,
    *,
    latency_ms: float | None = None,
    cost_usd: float | None = None,
    ttft_ms: float | None = None,
    require_ttft_if_budgeted: bool = False,
) -> ContractCheckResult:
    """Evaluate all configured assertions and return exact failure reasons."""
    failures: list[str] = []
    parsed_json: Any = None

    if assertions.requires_json():
        parsed_json, json_err = extract_json(response_text)
        if json_err is not None:
            failures.append(f"json_contract: {json_err}")
        elif not isinstance(parsed_json, dict) and (
            assertions.required_keys or assertions.field_types or assertions.enum_values
        ):
            failures.append(
                f"json_contract: expected top-level JSON object, got {type(parsed_json).__name__}"
            )
        elif isinstance(parsed_json, dict):
            for key in assertions.required_keys:
                found, _ = _resolve_dotted_key(parsed_json, key)
                if not found:
                    failures.append(f"required_keys: missing key '{key}'")

            for key, expected_type in assertions.field_types.items():
                found, val = _resolve_dotted_key(parsed_json, key)
                if not found:
                    failures.append(
                        f"field_types: missing key '{key}' (expected {expected_type})"
                    )
                elif not _matches_type(val, expected_type):
                    failures.append(
                        f"field_types: key '{key}' expected {expected_type}, got {type(val).__name__}"
                    )

            for key, allowed in assertions.enum_values.items():
                found, val = _resolve_dotted_key(parsed_json, key)
                if not found:
                    failures.append(f"enum_values: missing key '{key}'")
                elif val not in allowed:
                    failures.append(
                        f"enum_values: key '{key}' value {val!r} not in allowed {allowed!r}"
                    )

    for needle in assertions.contains:
        if needle not in response_text:
            failures.append(f"contains: expected substring {needle!r} not found")

    for forbidden in assertions.not_contains:
        if forbidden in response_text:
            failures.append(f"not_contains: forbidden substring {forbidden!r} found")

    for pattern in assertions.regex:
        if re.search(pattern, response_text, flags=re.MULTILINE) is None:
            failures.append(f"regex: pattern {pattern!r} did not match")

    if assertions.max_latency_ms is not None and latency_ms is not None:
        if latency_ms > assertions.max_latency_ms:
            failures.append(
                f"max_latency_ms: {latency_ms:.1f}ms exceeded budget {assertions.max_latency_ms:.1f}ms"
            )

    if assertions.max_ttft_ms is not None:
        if ttft_ms is None:
            if require_ttft_if_budgeted:
                failures.append(
                    "max_ttft_ms: TTFT was not measured (enable --stream to measure streaming TTFT)"
                )
        elif (
            isinstance(ttft_ms, bool)
            or not isinstance(ttft_ms, (int, float))
            or not math.isfinite(ttft_ms)
            or ttft_ms < 0
        ):
            failures.append("max_ttft_ms: invalid TTFT value")
        elif ttft_ms > assertions.max_ttft_ms:
            failures.append(
                f"max_ttft_ms: {ttft_ms:.1f}ms exceeded budget {assertions.max_ttft_ms:.1f}ms"
            )

    if assertions.max_cost_usd is not None and cost_usd is not None:
        if cost_usd > assertions.max_cost_usd:
            failures.append(
                f"max_cost_usd: ${cost_usd:.6f} exceeded budget ${assertions.max_cost_usd:.6f}"
            )

    return ContractCheckResult(
        passed=len(failures) == 0,
        failures=failures,
        parsed_json=parsed_json,
    )
