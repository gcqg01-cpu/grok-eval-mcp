"""Command-line interface for grok-eval-mcp."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from grok_eval_mcp import __version__
from grok_eval_mcp.client import GrokClient, GrokClientError, MockGrokClient
from grok_eval_mcp.mcp_server import McpStdioServer
from grok_eval_mcp.runner import (
    render_markdown_report,
    render_terminal_summary,
    run_suite,
)
from grok_eval_mcp.suite_loader import SuiteValidationError, load_suite

_STARTER_SUITE_JSON = {
    "name": "starter-grok-eval",
    "description": "Starter evaluation suite for JSON contracts and latency budgets.",
    "default_model": "grok-3",
    "system_prompt": "Return strict JSON matching the requested schema without extra commentary.",
    "temperature": 0.0,
    "cases": [
        {
            "id": "classify_ticket",
            "prompt": "Classify support ticket: 'Cannot reset API token on staging'. Return JSON with keys priority, category, summary.",
            "assertions": {
                "required_keys": ["priority", "category", "summary"],
                "field_types": {
                    "priority": "str",
                    "category": "str",
                    "summary": "str",
                },
                "enum_values": {
                    "priority": ["low", "medium", "high"],
                },
                "max_latency_ms": 5000,
            },
            "mock_response": "{\"priority\": \"high\", \"category\": \"auth\", \"summary\": \"API token reset failure on staging\"}",
        }
    ],
}

_STARTER_SUITE_YAML = """name: starter-grok-eval
description: Starter evaluation suite for JSON contracts and latency budgets.
default_model: grok-3
system_prompt: Return strict JSON matching the requested schema without extra commentary.
temperature: 0.0
cases:
  - id: classify_ticket
    prompt: "Classify support ticket: 'Cannot reset API token on staging'. Return JSON with keys priority, category, summary."
    assertions:
      required_keys: [priority, category, summary]
      field_types:
        priority: str
        category: str
        summary: str
      enum_values:
        priority: [low, medium, high]
      max_latency_ms: 5000
    mock_response: '{"priority": "high", "category": "auth", "summary": "API token reset failure on staging"}'
"""


def _cmd_init(args: argparse.Namespace) -> int:
    output = Path(args.output_path)
    if output.exists() and not args.force:
        print(
            f"Error: {output} already exists (pass --force to overwrite).",
            file=sys.stderr,
        )
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() in (".yaml", ".yml"):
        output.write_text(_STARTER_SUITE_YAML, encoding="utf-8")
    else:
        output.write_text(
            json.dumps(_STARTER_SUITE_JSON, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(f"Created starter eval suite at {output}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        suite = load_suite(args.suite_path)
    except SuiteValidationError as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"Valid suite '{suite.name}' ({len(suite.cases)} cases, default_model={suite.default_model})"
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        suite = load_suite(args.suite_path)
    except SuiteValidationError as exc:
        print(f"Suite error: {exc}", file=sys.stderr)
        return 1

    mode = "mock" if args.mock else "live"
    try:
        client = (
            MockGrokClient()
            if args.mock
            else GrokClient(
                base_url=args.base_url,
                allow_insecure_local=args.allow_insecure_local,
            )
        )
    except GrokClientError as exc:
        print(f"Client configuration error: {exc}", file=sys.stderr)
        return 1

    report = run_suite(
        suite,
        client,
        model=args.model,
        mode=mode,
        workers=args.workers,
    )
    print(render_terminal_summary(report))

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_markdown_report(report), encoding="utf-8")

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    if args.fail_under is not None and report.pass_rate < args.fail_under:
        print(
            f"Pass rate {report.pass_rate:.4f} is below --fail-under {args.fail_under:.4f}",
            file=sys.stderr,
        )
        return 1
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    server = McpStdioServer(workspace=args.workspace)
    server.serve(sys.stdin, sys.stdout)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grok-eval",
        description="Evaluate prompts, JSON contracts, latency, and token cost against xAI's Grok API.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Scaffold a starter evaluation suite (.json or .yaml).")
    p_init.add_argument("output_path", help="Destination file path.")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing file.")
    p_init.set_defaults(func=_cmd_init)

    p_val = sub.add_parser("validate", help="Statically validate an evaluation suite file.")
    p_val.add_argument("suite_path", help="Path to .json or .yaml/.yml suite file.")
    p_val.set_defaults(func=_cmd_validate)

    p_run = sub.add_parser("run", help="Run an evaluation suite in live or mock mode.")
    p_run.add_argument("suite_path", help="Path to .json or .yaml/.yml suite file.")
    p_run.add_argument("--model", default=None, help="Override model name (default: suite default_model).")
    p_run.add_argument("--mock", action="store_true", help="Run offline using deterministic MockGrokClient.")
    p_run.add_argument("--report", default=None, help="Write Markdown report to this path.")
    p_run.add_argument("--json-out", default=None, help="Write full JSON report to this path.")
    p_run.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="Exit non-zero if pass rate is below threshold (0.0 to 1.0).",
    )
    p_run.add_argument("--workers", type=int, default=4, help="Max concurrent workers (default: 4).")
    p_run.add_argument("--base-url", default=None, help="Override XAI_BASE_URL.")
    p_run.add_argument(
        "--allow-insecure-local",
        action="store_true",
        help="Allow http:// only for 127.0.0.1/localhost testing.",
    )
    p_run.set_defaults(func=_cmd_run)

    p_mcp = sub.add_parser("mcp", help="Launch the JSON-RPC 2.0 stdio MCP server.")
    p_mcp.add_argument("--workspace", default=".", help="Sandboxed workspace root directory.")
    p_mcp.set_defaults(func=_cmd_mcp)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
