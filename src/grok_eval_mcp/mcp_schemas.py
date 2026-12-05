"""JSON Schema tool definitions exposed by the grok-eval-mcp stdio MCP server."""

from __future__ import annotations

from typing import Any

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "list_eval_suites",
        "description": "Discover JSON/YAML evaluation suite files inside the sandboxed workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Relative directory inside the workspace (default: '.').",
                    "default": ".",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "validate_eval_suite",
        "description": "Parse and statically validate a JSON or YAML evaluation suite file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "suite_path": {
                    "type": "string",
                    "description": "Path to the suite file inside the workspace.",
                }
            },
            "required": ["suite_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_eval_suite",
        "description": "Execute an evaluation suite in mock or live Grok API mode and return metrics + Markdown report.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "suite_path": {
                    "type": "string",
                    "description": "Path to the suite file inside the workspace.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["mock", "live"],
                    "default": "mock",
                    "description": "Execution mode: 'mock' (offline) or 'live' (requires XAI_API_KEY).",
                },
                "model": {
                    "type": "string",
                    "description": "Optional Grok model override (e.g. 'grok-3', 'grok-3-mini').",
                },
                "workers": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 16,
                    "default": 4,
                    "description": "Concurrency worker count.",
                },
                "stream": {
                    "type": "boolean",
                    "default": False,
                    "description": "Stream completions over SSE and measure Time-To-First-Token (TTFT).",
                },
            },
            "required": ["suite_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_json_contract",
        "description": "Validate raw model output text against JSON schema, regex, substring, and budget assertions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "response_text": {"type": "string"},
                "required_keys": {"type": "array", "items": {"type": "string"}},
                "field_types": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                },
                "contains": {"type": "array", "items": {"type": "string"}},
                "not_contains": {"type": "array", "items": {"type": "string"}},
                "regex": {"type": "array", "items": {"type": "string"}},
                "enum_values": {"type": "object"},
                "json_required": {"type": "boolean", "default": False},
                "max_latency_ms": {"type": "number"},
                "max_ttft_ms": {"type": "number"},
                "max_cost_usd": {"type": "number"},
                "latency_ms": {"type": "number"},
                "ttft_ms": {"type": "number"},
                "cost_usd": {"type": "number"},
            },
            "required": ["response_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "diff_eval_runs",
        "description": "Compare two saved evaluation JSON reports inside the workspace and detect pass/latency/TTFT/cost regressions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline_path": {
                    "type": "string",
                    "description": "Path to baseline evaluation JSON report inside the workspace.",
                },
                "candidate_path": {
                    "type": "string",
                    "description": "Path to candidate evaluation JSON report inside the workspace.",
                },
                "allow_suite_mismatch": {
                    "type": "boolean",
                    "default": False,
                    "description": "Allow comparing reports from different suite names.",
                },
                "max_latency_regression_pct": {
                    "type": "number",
                    "description": "Maximum allowed p95 latency percentage increase before flagging a regression.",
                },
                "max_ttft_regression_pct": {
                    "type": "number",
                    "description": "Maximum allowed p95 TTFT percentage increase before flagging a regression.",
                },
                "max_cost_regression_pct": {
                    "type": "number",
                    "description": "Maximum allowed estimated cost percentage increase before flagging a regression.",
                },
            },
            "required": ["baseline_path", "candidate_path"],
            "additionalProperties": False,
        },
    },
]
