"""Suite loader and validator supporting JSON and YAML evaluation suites."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from grok_eval_mcp.models import (
    SUPPORTED_FIELD_TYPES,
    AssertionSpec,
    EvalCase,
    EvalSuite,
    ModelPricing,
)
from grok_eval_mcp.yaml_parser import YamlParseError, parse_simple_yaml


class SuiteValidationError(ValueError):
    """Raised when an evaluation suite file cannot be parsed or fails validation."""


def _as_str_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise SuiteValidationError(f"Field '{field_name}' must be a list of strings")
    return list(value)


def _as_optional_number(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SuiteValidationError(f"Field '{field_name}' must be a number")
    num = float(value)
    if not math.isfinite(num):
        raise SuiteValidationError(f"Field '{field_name}' must be a finite number")
    if num < 0:
        raise SuiteValidationError(f"Field '{field_name}' must be non-negative")
    return num


def _parse_assertions(raw: Any, case_id: str) -> AssertionSpec:
    if raw is None:
        return AssertionSpec()
    if not isinstance(raw, dict):
        raise SuiteValidationError(f"Case '{case_id}': 'assertions' must be a mapping")

    required_keys = _as_str_list(raw.get("required_keys"), f"{case_id}.assertions.required_keys")
    contains = _as_str_list(raw.get("contains"), f"{case_id}.assertions.contains")
    not_contains = _as_str_list(raw.get("not_contains"), f"{case_id}.assertions.not_contains")
    regex_list = _as_str_list(raw.get("regex"), f"{case_id}.assertions.regex")
    for pattern in regex_list:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise SuiteValidationError(
                f"Case '{case_id}': invalid regex '{pattern}': {exc}"
            ) from exc

    field_types_raw = raw.get("field_types") or {}
    if not isinstance(field_types_raw, dict):
        raise SuiteValidationError(f"Case '{case_id}': 'field_types' must be a mapping")
    field_types: dict[str, str] = {}
    for key, type_name in field_types_raw.items():
        if not isinstance(key, str) or not isinstance(type_name, str):
            raise SuiteValidationError(
                f"Case '{case_id}': 'field_types' keys and values must be strings"
            )
        if type_name not in SUPPORTED_FIELD_TYPES:
            raise SuiteValidationError(
                f"Case '{case_id}': unsupported field type '{type_name}' for '{key}' "
                f"(supported: {', '.join(sorted(SUPPORTED_FIELD_TYPES))})"
            )
        field_types[key] = type_name

    enum_raw = raw.get("enum_values") or {}
    if not isinstance(enum_raw, dict):
        raise SuiteValidationError(f"Case '{case_id}': 'enum_values' must be a mapping")
    enum_values: dict[str, list[Any]] = {}
    for key, allowed in enum_raw.items():
        if not isinstance(key, str) or not isinstance(allowed, list) or not allowed:
            raise SuiteValidationError(
                f"Case '{case_id}': 'enum_values.{key}' must be a non-empty list"
            )
        enum_values[key] = list(allowed)

    json_required = raw.get("json_required", False)
    if not isinstance(json_required, bool):
        raise SuiteValidationError(f"Case '{case_id}': 'json_required' must be a boolean")

    return AssertionSpec(
        required_keys=required_keys,
        field_types=field_types,
        contains=contains,
        not_contains=not_contains,
        regex=regex_list,
        enum_values=enum_values,
        max_latency_ms=_as_optional_number(raw.get("max_latency_ms"), f"{case_id}.max_latency_ms"),
        max_ttft_ms=_as_optional_number(raw.get("max_ttft_ms"), f"{case_id}.max_ttft_ms"),
        max_cost_usd=_as_optional_number(raw.get("max_cost_usd"), f"{case_id}.max_cost_usd"),
        json_required=json_required,
    )


def _parse_pricing(raw: Any) -> dict[str, ModelPricing]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SuiteValidationError("Suite 'pricing' must be a mapping of model -> pricing")
    out: dict[str, ModelPricing] = {}
    for model_name, spec in raw.items():
        if not isinstance(spec, dict):
            raise SuiteValidationError(f"Pricing for '{model_name}' must be a mapping")
        inp = _as_optional_number(
            spec.get("input_per_1m_usd"), f"pricing.{model_name}.input_per_1m_usd"
        )
        outp = _as_optional_number(
            spec.get("output_per_1m_usd"), f"pricing.{model_name}.output_per_1m_usd"
        )
        if inp is None or outp is None:
            raise SuiteValidationError(
                f"Pricing for '{model_name}' requires 'input_per_1m_usd' and 'output_per_1m_usd'"
            )
        out[str(model_name)] = ModelPricing(input_per_1m_usd=inp, output_per_1m_usd=outp)
    return out


def validate_suite_dict(data: Any, source_path: str | None = None) -> EvalSuite:
    """Validate a raw dictionary and build a typed EvalSuite."""
    if not isinstance(data, dict):
        raise SuiteValidationError("Suite root must be a JSON object or YAML mapping")

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SuiteValidationError("Suite requires a non-empty string 'name'")

    raw_cases = data.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise SuiteValidationError("Suite requires a non-empty 'cases' list")

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    for idx, raw_case in enumerate(raw_cases):
        if not isinstance(raw_case, dict):
            raise SuiteValidationError(f"Case at index {idx} must be a mapping")
        case_id = raw_case.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise SuiteValidationError(f"Case at index {idx} requires a non-empty string 'id'")
        if case_id in seen_ids:
            raise SuiteValidationError(f"Duplicate case id '{case_id}'")
        seen_ids.add(case_id)

        prompt = raw_case.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise SuiteValidationError(f"Case '{case_id}' requires a non-empty string 'prompt'")

        mock_resp = raw_case.get("mock_response")
        if mock_resp is not None and not isinstance(mock_resp, str):
            mock_resp = json.dumps(mock_resp, ensure_ascii=False)

        case_temp = raw_case.get("temperature")
        if case_temp is not None and (
            isinstance(case_temp, bool) or not isinstance(case_temp, (int, float))
        ):
            raise SuiteValidationError(f"Case '{case_id}': 'temperature' must be a number")

        max_tokens = raw_case.get("max_tokens")
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
        ):
            raise SuiteValidationError(f"Case '{case_id}': 'max_tokens' must be a positive integer")

        cases.append(
            EvalCase(
                id=case_id.strip(),
                prompt=prompt,
                system_prompt=raw_case.get("system_prompt"),
                temperature=float(case_temp) if case_temp is not None else None,
                max_tokens=max_tokens,
                assertions=_parse_assertions(raw_case.get("assertions"), case_id),
                mock_response=mock_resp,
                mock_latency_ms=_as_optional_number(
                    raw_case.get("mock_latency_ms"), f"{case_id}.mock_latency_ms"
                ),
                mock_ttft_ms=_as_optional_number(
                    raw_case.get("mock_ttft_ms"), f"{case_id}.mock_ttft_ms"
                ),
                mock_prompt_tokens=raw_case.get("mock_prompt_tokens"),
                mock_completion_tokens=raw_case.get("mock_completion_tokens"),
                tags=_as_str_list(raw_case.get("tags"), f"{case_id}.tags"),
            )
        )

    suite_temp = data.get("temperature", 0.0)
    if isinstance(suite_temp, bool) or not isinstance(suite_temp, (int, float)):
        raise SuiteValidationError("Suite 'temperature' must be a number")

    default_model = data.get("default_model", "grok-3")
    if not isinstance(default_model, str) or not default_model.strip():
        raise SuiteValidationError("Suite 'default_model' must be a non-empty string")

    return EvalSuite(
        name=name.strip(),
        description=str(data.get("description") or ""),
        default_model=default_model.strip(),
        system_prompt=data.get("system_prompt"),
        temperature=float(suite_temp),
        max_tokens=data.get("max_tokens"),
        cases=cases,
        pricing=_parse_pricing(data.get("pricing")),
        source_path=source_path,
    )


def load_suite_from_text(text: str, fmt: str, source_path: str | None = None) -> EvalSuite:
    """Parse and validate a suite from raw JSON or YAML text."""
    fmt_lower = fmt.lower().lstrip(".")
    if fmt_lower == "json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SuiteValidationError(f"Invalid JSON suite: {exc}") from exc
    elif fmt_lower in ("yaml", "yml"):
        try:
            data = parse_simple_yaml(text)
        except YamlParseError as exc:
            raise SuiteValidationError(f"Invalid YAML suite: {exc}") from exc
    else:
        raise SuiteValidationError(
            f"Unsupported suite format '.{fmt_lower}' (expected .json, .yaml, or .yml)"
        )
    return validate_suite_dict(data, source_path=source_path)


def load_suite(path: str | Path) -> EvalSuite:
    """Load and validate an evaluation suite from a .json, .yaml, or .yml file."""
    file_path = Path(path)
    if not file_path.exists():
        raise SuiteValidationError(f"Suite file not found: {file_path}")
    if not file_path.is_file():
        raise SuiteValidationError(f"Suite path is not a file: {file_path}")
    text = file_path.read_text(encoding="utf-8")
    return load_suite_from_text(text, file_path.suffix, source_path=str(file_path))
