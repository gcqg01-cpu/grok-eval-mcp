"""Tests for JSON/YAML suite loading and deterministic contract assertions."""

from __future__ import annotations

from pathlib import Path

import pytest

from grok_eval_mcp.models import AssertionSpec
from grok_eval_mcp.schema_validator import evaluate_assertions, extract_json
from grok_eval_mcp.suite_loader import SuiteValidationError, load_suite, load_suite_from_text

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_example_json_suite() -> None:
    suite = load_suite(REPO_ROOT / "examples" / "coding_assistant_suite.json")
    assert suite.name == "coding-assistant-contracts"
    assert suite.default_model == "grok-3"
    assert len(suite.cases) == 3
    assert suite.cases[0].id == "pr_review_json"
    assert suite.cases[0].assertions.required_keys == [
        "severity",
        "category",
        "fix_summary",
        "safe_snippet",
    ]


def test_load_example_yaml_suite() -> None:
    suite = load_suite(REPO_ROOT / "examples" / "structured_extraction_suite.yaml")
    assert suite.name == "structured-extraction-suite"
    assert suite.default_model == "grok-3-mini"
    assert len(suite.cases) == 2
    assert suite.cases[0].assertions.field_types["error_rate_pct"] == "float"
    assert suite.cases[0].assertions.enum_values["severity"] == ["P0", "P1", "P2", "P3"]
    assert suite.cases[1].assertions.regex == ["INV-2026-0842"]


def test_load_yaml_with_block_scalar_and_pricing_override() -> None:
    yaml_text = """
name: block-scalar-suite
default_model: grok-3
pricing:
  grok-3:
    input_per_1m_usd: 1.5
    output_per_1m_usd: 6.0
cases:
  - id: c1
    prompt: |
      Line one of prompt.
      Line two of prompt.
    assertions:
      contains:
        - ok
"""
    suite = load_suite_from_text(yaml_text, "yaml")
    assert suite.cases[0].prompt == "Line one of prompt.\nLine two of prompt."
    assert suite.pricing["grok-3"].input_per_1m_usd == 1.5


@pytest.mark.parametrize(
    "bad_text,fmt",
    [
        ("{not valid json", "json"),
        ("[]", "json"),
        ('{"name": "empty-cases", "cases": []}', "json"),
        ('{"name": "dup", "cases": [{"id": "a", "prompt": "p"}, {"id": "a", "prompt": "q"}]}', "json"),
        ("name: bad\n\tcases: []", "yaml"),
        ('name: "unclosed quote\ncases:\n  - id: a\n    prompt: hi', "yaml"),
        ("name: bad-type\ncases:\n  - id: a\n    prompt: hi\n    assertions:\n      field_types:\n        x: datetime", "yaml"),
        ("name: bad-regex\ncases:\n  - id: a\n    prompt: hi\n    assertions:\n      regex: ['[unclosed']", "yaml"),
    ],
)
def test_negative_malformed_suites_raise_validation_error(bad_text: str, fmt: str) -> None:
    with pytest.raises(SuiteValidationError):
        load_suite_from_text(bad_text, fmt)


def test_extract_json_raw_fenced_and_embedded() -> None:
    val1, err1 = extract_json('{"ok": true, "count": 3}')
    assert err1 is None and val1 == {"ok": True, "count": 3}

    fenced = "Here is the output:\n```json\n{\"status\": \"ready\", \"items\": [1, 2]}\n```\nDone."
    val2, err2 = extract_json(fenced)
    assert err2 is None and val2 == {"status": "ready", "items": [1, 2]}

    embedded = 'Result: {"nested": {"flag": false}} (verified)'
    val3, err3 = extract_json(embedded)
    assert err3 is None and val3 == {"nested": {"flag": False}}


def test_assertions_pass_for_valid_contract() -> None:
    spec = AssertionSpec(
        required_keys=["status", "count", "score", "active", "tags", "meta.env"],
        field_types={
            "status": "str",
            "count": "int",
            "score": "float",
            "active": "bool",
            "tags": "list",
            "meta": "dict",
        },
        enum_values={"status": ["ok", "degraded"]},
        contains=["prod"],
        not_contains=["ERROR"],
        regex=[r'"count":\s*5'],
        max_latency_ms=500.0,
        max_cost_usd=0.01,
    )
    raw = (
        '```json\n'
        '{"status": "ok", "count": 5, "score": 0.98, "active": true, '
        '"tags": ["a"], "meta": {"env": "prod"}}\n'
        '```'
    )
    res = evaluate_assertions(raw, spec, latency_ms=120.0, cost_usd=0.002)
    assert res.passed is True
    assert res.failures == []
    assert res.parsed_json["meta"]["env"] == "prod"


def test_negative_contract_violations_report_exact_reasons() -> None:
    # Deliberately violate every assertion category including bool-vs-int trap
    spec = AssertionSpec(
        required_keys=["id", "missing_field"],
        field_types={"count": "int", "score": "float"},
        enum_values={"status": ["open", "closed"]},
        contains=["expected_phrase"],
        not_contains=["FORBIDDEN"],
        regex=[r"^SUCCESS:"],
        max_latency_ms=100.0,
        max_cost_usd=0.001,
    )
    raw = '{"id": "1", "count": true, "score": "high", "status": "unknown", "note": "FORBIDDEN"}'
    res = evaluate_assertions(raw, spec, latency_ms=250.5, cost_usd=0.005)
    assert res.passed is False
    joined = "\n".join(res.failures)
    assert "required_keys: missing key 'missing_field'" in joined
    assert "field_types: key 'count' expected int, got bool" in joined
    assert "field_types: key 'score' expected float, got str" in joined
    assert "enum_values: key 'status'" in joined
    assert "contains: expected substring 'expected_phrase'" in joined
    assert "not_contains: forbidden substring 'FORBIDDEN'" in joined
    assert "regex: pattern '^SUCCESS:'" in joined
    assert "max_latency_ms:" in joined
    assert "max_cost_usd:" in joined
