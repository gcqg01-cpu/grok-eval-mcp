"""Spec-compliant JSON-RPC 2.0 stdio MCP server for grok-eval-mcp."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, TextIO

from grok_eval_mcp import __version__
from grok_eval_mcp.client import GrokClient, GrokClientError, MockGrokClient
from grok_eval_mcp.models import AssertionSpec
from grok_eval_mcp.runner import render_markdown_report, run_suite
from grok_eval_mcp.schema_validator import evaluate_assertions
from grok_eval_mcp.suite_loader import SuiteValidationError, load_suite

MCP_PROTOCOL_VERSION = "2024-11-05"
_IGNORED_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules", "dist", "build"}
)
_SUITE_EXTENSIONS: frozenset[str] = frozenset({".json", ".yaml", ".yml"})


class WorkspaceSandboxError(PermissionError):
    """Raised when a requested path escapes the configured workspace root."""


class WorkspaceSandbox:
    """Resolves user paths strictly inside a configured workspace root."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def resolve_path(self, user_path: str) -> Path:
        if not isinstance(user_path, str) or not user_path.strip():
            raise WorkspaceSandboxError("Path must be a non-empty string")
        raw = Path(user_path)
        candidate = (raw if raw.is_absolute() else (self.root / raw)).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise WorkspaceSandboxError(
                f"Access denied: path '{user_path}' escapes workspace root"
            ) from exc
        return candidate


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
                "max_cost_usd": {"type": "number"},
                "latency_ms": {"type": "number"},
                "cost_usd": {"type": "number"},
            },
            "required": ["response_text"],
            "additionalProperties": False,
        },
    },
]


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


def _tool_result(payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
        "structuredContent": payload,
        "isError": is_error,
    }


class McpStdioServer:
    """Stateful JSON-RPC 2.0 MCP server operating over stdio streams."""

    def __init__(self, workspace: str | Path = ".") -> None:
        self.sandbox = WorkspaceSandbox(workspace)

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _jsonrpc_error(None, -32600, "Invalid JSON-RPC 2.0 request")

        method = message.get("method")
        req_id = message.get("id")
        params = message.get("params") or {}

        # Notifications carry no 'id' and expect no response.
        if method == "notifications/initialized" or (
            isinstance(method, str) and method.startswith("notifications/") and req_id is None
        ):
            return None

        if method == "initialize":
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "grok-eval-mcp", "version": __version__},
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            if not isinstance(params, dict):
                return _jsonrpc_error(req_id, -32602, "Invalid params for tools/call")
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                return _jsonrpc_error(req_id, -32602, "Tool 'name' and 'arguments' required")
            return self._dispatch_tool(req_id, tool_name, arguments)

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    def _dispatch_tool(
        self, req_id: Any, tool_name: str, args: dict[str, Any]
    ) -> dict[str, Any]:
        handlers = {
            "list_eval_suites": self._tool_list_eval_suites,
            "validate_eval_suite": self._tool_validate_eval_suite,
            "run_eval_suite": self._tool_run_eval_suite,
            "check_json_contract": self._tool_check_json_contract,
        }
        handler = handlers.get(tool_name)
        if handler is None:
            return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name}")

        try:
            payload = handler(args)
            return _jsonrpc_result(req_id, _tool_result(payload, is_error=False))
        except (WorkspaceSandboxError, SuiteValidationError, GrokClientError, ValueError) as exc:
            return _jsonrpc_result(
                req_id,
                _tool_result({"error": str(exc)}, is_error=True),
            )

    def _tool_list_eval_suites(self, args: dict[str, Any]) -> dict[str, Any]:
        rel_dir = str(args.get("directory", "."))
        target_dir = self.sandbox.resolve_path(rel_dir)
        if not target_dir.exists() or not target_dir.is_dir():
            raise ValueError(f"Directory not found: {rel_dir}")

        suites: list[dict[str, Any]] = []
        for path in sorted(target_dir.rglob("*")):
            if any(part in _IGNORED_DIRS for part in path.parts):
                continue
            if not path.is_file() or path.suffix.lower() not in _SUITE_EXTENSIONS:
                continue
            try:
                suite = load_suite(path)
                suites.append(
                    {
                        "path": path.relative_to(self.sandbox.root).as_posix(),
                        "suite_name": suite.name,
                        "default_model": suite.default_model,
                        "case_count": len(suite.cases),
                    }
                )
            except SuiteValidationError:
                continue
        return {"directory": rel_dir, "count": len(suites), "suites": suites}

    def _tool_validate_eval_suite(self, args: dict[str, Any]) -> dict[str, Any]:
        suite_path = self.sandbox.resolve_path(str(args.get("suite_path", "")))
        suite = load_suite(suite_path)
        return {
            "valid": True,
            "path": suite_path.relative_to(self.sandbox.root).as_posix(),
            "suite_name": suite.name,
            "default_model": suite.default_model,
            "case_count": len(suite.cases),
            "case_ids": [c.id for c in suite.cases],
        }

    def _tool_run_eval_suite(self, args: dict[str, Any]) -> dict[str, Any]:
        suite_path = self.sandbox.resolve_path(str(args.get("suite_path", "")))
        suite = load_suite(suite_path)
        mode = str(args.get("mode", "mock")).lower()
        if mode not in ("mock", "live"):
            raise ValueError(f"Invalid mode '{mode}'; expected 'mock' or 'live'")
        workers = int(args.get("workers", 4))
        model = args.get("model")
        client = MockGrokClient() if mode == "mock" else GrokClient()
        report = run_suite(suite, client, model=model, mode=mode, workers=workers)
        return {
            "summary": report.to_dict(),
            "markdown": render_markdown_report(report),
        }

    def _tool_check_json_contract(self, args: dict[str, Any]) -> dict[str, Any]:
        response_text = args.get("response_text")
        if not isinstance(response_text, str):
            raise ValueError("'response_text' must be a string")
        spec = AssertionSpec(
            required_keys=list(args.get("required_keys") or []),
            field_types=dict(args.get("field_types") or {}),
            contains=list(args.get("contains") or []),
            not_contains=list(args.get("not_contains") or []),
            regex=list(args.get("regex") or []),
            enum_values=dict(args.get("enum_values") or {}),
            max_latency_ms=args.get("max_latency_ms"),
            max_cost_usd=args.get("max_cost_usd"),
            json_required=bool(args.get("json_required", False)),
        )
        result = evaluate_assertions(
            response_text,
            spec,
            latency_ms=args.get("latency_ms"),
            cost_usd=args.get("cost_usd"),
        )
        return {
            "passed": result.passed,
            "failures": result.failures,
            "parsed_json": result.parsed_json,
        }

    def serve(self, input_stream: TextIO, output_stream: TextIO) -> None:
        """Read newline-delimited JSON-RPC 2.0 messages until EOF."""
        for raw_line in input_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                response = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
            else:
                response = self.handle_request(message)
            if response is not None:
                output_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
                output_stream.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="grok-eval-mcp",
        description="Run the grok-eval-mcp stdio JSON-RPC 2.0 MCP server.",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Workspace root directory for sandboxed suite discovery and execution.",
    )
    parsed = parser.parse_args(argv)
    server = McpStdioServer(workspace=parsed.workspace)
    server.serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
