"""Tests for CLI commands and full MCP JSON-RPC 2.0 stdio server round-trips."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from grok_eval_mcp.cli import main as cli_main
from grok_eval_mcp.mcp_server import McpStdioServer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_mcp_session(workspace: Path, requests: list[str]) -> list[dict[str, Any]]:
    server = McpStdioServer(workspace=workspace)
    in_stream = io.StringIO("\n".join(requests) + "\n")
    out_stream = io.StringIO()
    server.serve(in_stream, out_stream)
    lines = [line for line in out_stream.getvalue().splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def test_cli_init_validate_and_run_mock(tmp_path: Path) -> None:
    suite_json = tmp_path / "starter.json"
    suite_yaml = tmp_path / "starter.yaml"
    report_md = tmp_path / "report.md"
    report_json = tmp_path / "report.json"

    assert cli_main(["init", str(suite_json)]) == 0
    assert cli_main(["init", str(suite_yaml)]) == 0
    assert cli_main(["validate", str(suite_json)]) == 0
    assert cli_main(["validate", str(suite_yaml)]) == 0

    exit_code = cli_main(
        [
            "run",
            str(suite_json),
            "--mock",
            "--fail-under",
            "1.0",
            "--report",
            str(report_md),
            "--json-out",
            str(report_json),
            "--workers",
            "2",
        ]
    )
    assert exit_code == 0
    assert report_md.exists() and "Evaluation Report: starter-grok-eval" in report_md.read_text(encoding="utf-8")
    payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert payload["pass_rate"] == 1.0
    assert payload["passed_cases"] == 1


def test_negative_cli_contract_violation_exits_nonzero(tmp_path: Path) -> None:
    failing_suite = tmp_path / "failing.json"
    failing_suite.write_text(
        json.dumps(
            {
                "name": "failing-contract-suite",
                "default_model": "grok-3",
                "cases": [
                    {
                        "id": "broken_contract",
                        "prompt": "Return JSON with status and score.",
                        "assertions": {
                            "required_keys": ["status", "score"],
                            "field_types": {"score": "int"},
                            "not_contains": ["ERROR"],
                        },
                        "mock_response": '{"status": "ERROR", "score": "not-an-int"}',
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    exit_code = cli_main(["run", str(failing_suite), "--mock", "--fail-under", "1.0"])
    assert exit_code == 1


def test_mcp_full_stdio_roundtrip_all_five_tools(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    (workspace / "examples").mkdir(parents=True)
    for fname in ("coding_assistant_suite.json", "structured_extraction_suite.yaml"):
        src = REPO_ROOT / "examples" / fname
        (workspace / "examples" / fname).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    # Save two valid report JSONs inside the workspace for diff_eval_runs
    base_rep = workspace / "baseline.json"
    cand_rep = workspace / "candidate.json"
    assert cli_main(["run", str(workspace / "examples" / "coding_assistant_suite.json"), "--mock", "--stream", "--json-out", str(base_rep)]) == 0
    assert cli_main(["run", str(workspace / "examples" / "coding_assistant_suite.json"), "--mock", "--stream", "--json-out", str(cand_rep)]) == 0

    requests = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "list_eval_suites", "arguments": {"directory": "examples"}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "validate_eval_suite",
                    "arguments": {"suite_path": "examples/structured_extraction_suite.yaml"},
                },
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "run_eval_suite",
                    "arguments": {
                        "suite_path": "examples/coding_assistant_suite.json",
                        "mode": "mock",
                        "workers": 2,
                        "stream": True,
                    },
                },
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "check_json_contract",
                    "arguments": {
                        "response_text": '```json\n{"severity": "P1", "count": 2}\n```',
                        "required_keys": ["severity", "count"],
                        "field_types": {"severity": "str", "count": "int"},
                        "enum_values": {"severity": ["P0", "P1"]},
                        "max_ttft_ms": 100.0,
                        "ttft_ms": 42.5,
                    },
                },
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "diff_eval_runs",
                    "arguments": {
                        "baseline_path": "baseline.json",
                        "candidate_path": "candidate.json",
                    },
                },
            }
        ),
    ]

    responses = _run_mcp_session(workspace, requests)
    # notifications/initialized emits no response -> 8 responses total
    assert len(responses) == 8

    # 1. initialize
    assert responses[0]["id"] == 1
    assert responses[0]["result"]["serverInfo"]["name"] == "grok-eval-mcp"
    assert responses[0]["result"]["serverInfo"]["version"] == "0.2.0"

    # 2. ping
    assert responses[1]["id"] == 2
    assert responses[1]["result"] == {}

    # 3. tools/list
    tool_names = [t["name"] for t in responses[2]["result"]["tools"]]
    assert tool_names == [
        "list_eval_suites",
        "validate_eval_suite",
        "run_eval_suite",
        "check_json_contract",
        "diff_eval_runs",
    ]

    # 4. list_eval_suites
    list_data = responses[3]["result"]["structuredContent"]
    assert responses[3]["result"]["isError"] is False
    assert list_data["count"] == 2

    # 5. validate_eval_suite
    val_data = responses[4]["result"]["structuredContent"]
    assert val_data["valid"] is True
    assert val_data["case_count"] == 2

    # 6. run_eval_suite (streaming)
    run_data = responses[5]["result"]["structuredContent"]
    assert run_data["summary"]["pass_rate"] == 1.0
    assert run_data["summary"]["p50_ttft_ms"] is not None
    assert run_data["summary"]["p95_ttft_ms"] is not None
    assert "# Evaluation Report:" in run_data["markdown"]
    assert "TTFT (ms)" in run_data["markdown"]

    # 7. check_json_contract
    check_data = responses[6]["result"]["structuredContent"]
    assert check_data["passed"] is True
    assert check_data["parsed_json"] == {"severity": "P1", "count": 2}

    # 8. diff_eval_runs
    diff_data = responses[7]["result"]["structuredContent"]
    assert responses[7]["result"]["isError"] is False
    assert diff_data["diff"]["has_regression"] is False
    assert diff_data["diff"]["pass_rate_delta"] == 0.0
    assert "# Evaluation Diff Report:" in diff_data["markdown"]


def test_negative_mcp_path_traversal_and_unknown_methods(tmp_path: Path) -> None:
    workspace = tmp_path / "sandbox"
    workspace.mkdir()
    outside = tmp_path / "secret_outside.json"
    outside.write_text('{"name": "outside", "cases": [{"id": "a", "prompt": "p"}]}', encoding="utf-8")

    requests = [
        "{malformed json line",
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "unknown/method"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "nonexistent_tool", "arguments": {}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "list_eval_suites", "arguments": {"directory": "../.."}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "validate_eval_suite",
                    "arguments": {"suite_path": "../../etc/passwd"},
                },
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "validate_eval_suite",
                    "arguments": {"suite_path": str(outside)},
                },
            }
        ),
        # Confirm server loop is still alive after all errors above
        json.dumps({"jsonrpc": "2.0", "id": 15, "method": "ping"}),
    ]

    responses = _run_mcp_session(workspace, requests)
    assert len(responses) == 7

    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["id"] == 10 and responses[1]["error"]["code"] == -32601
    assert responses[2]["id"] == 11 and responses[2]["error"]["code"] == -32602

    for idx in (3, 4, 5):
        res = responses[idx]["result"]
        assert res["isError"] is True
        assert "escapes workspace root" in res["structuredContent"]["error"]

    assert responses[6]["id"] == 15 and responses[6]["result"] == {}
