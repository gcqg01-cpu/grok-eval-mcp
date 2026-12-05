# Changelog

All notable changes to `grok-eval-mcp` are documented in this file.

## [0.2.0] - 2026-12-06

### Added
- **Streaming TTFT (Time-To-First-Token) measurement**:
  - `grok-eval run --stream` and MCP `run_eval_suite(..., stream=true)` stream completions over SSE (`stream: true`, `stream_options: {"include_usage": true}`), measuring deterministic TTFT on the first non-empty content delta.
  - Added `max_ttft_ms` assertion budget, `mock_ttft_ms` case override, `CaseResult.ttft_ms`, and `SuiteReport.p50_ttft_ms` / `p95_ttft_ms`.
  - Fail-closed SLA enforcement: cases declaring `max_ttft_ms` fail explicitly if executed without `--stream`.
  - Markdown and terminal reports automatically include TTFT columns and percentiles when streaming is enabled.
- **Run-to-run regression comparison (`grok-eval diff` & `diff_eval_runs`)**:
  - Added `grok_eval_mcp.diff` (`CaseDiff`, `RunDiff`, `ReportDiffError`, `load_report_json`, `diff_reports`, `render_diff_terminal`, `render_diff_markdown`).
  - Added `grok-eval diff <baseline_json> <candidate_json>` CLI subcommand with `--json`, `--report`, `--json-out`, `--fail-on-regression`, `--allow-suite-mismatch`, `--max-latency-regression-pct`, `--max-ttft-regression-pct`, and `--max-cost-regression-pct`.
  - Added 5th sandboxed MCP tool `diff_eval_runs` with strict workspace path validation on both report paths.
- **Modularization & Hardening**:
  - Centralized package version in `grok_eval_mcp._version` (`0.2.0`) and extracted MCP tool schemas into `grok_eval_mcp.mcp_schemas`.
  - Hardened numeric suite validation to reject non-finite (`NaN`/`Infinity`) values.

## [0.1.0] - 2026-12-05

### Added
- Initial release with zero-dependency Python 3.10+ stdlib CLI (`init`, `validate`, `run`, `mcp`), JSON/YAML suite loader, deterministic JSON contract evaluator, HTTPS `GrokClient` with retries & secret redaction, `MockGrokClient`, and 4-tool stdio JSON-RPC 2.0 MCP server.
