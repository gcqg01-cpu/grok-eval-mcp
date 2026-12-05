# grok-eval-mcp

Zero-dependency Python CLI and stdio **Model Context Protocol (MCP)** server for evaluating prompts, JSON contracts, latency percentiles, and estimated token costs against **xAI's Grok API** — designed to plug directly into **Grok Build** and local CI pipelines.

## Why It Exists

Prompt changes break production pipelines silently: a field switches from `int` to `str`, a fenced JSON block leaks prose, p95 latency creeps past an SLA, or a model swap triples token cost. `grok-eval-mcp` gives you:

- **Deterministic contract assertions** (`required_keys`, `field_types`, `enum_values`, `contains`, `not_contains`, `regex`, `max_latency_ms`, `max_ttft_ms`, `max_cost_usd`).
- **Streaming TTFT (Time-To-First-Token) tracking (`--stream`)** via native SSE parsing in live mode and deterministic TTFT simulation in `--mock` mode, with fail-closed `max_ttft_ms` enforcement.
- **Run-to-run regression diffing (`grok-eval diff` & `diff_eval_runs`)** comparing baseline vs candidate JSON reports across pass rate, p50/p95 latency, p50/p95 TTFT, token usage, and estimated cost with CI exit-code gates (`--fail-on-regression`).
- **Offline CI mode (`--mock`)** so every PR validates suite structure and contract plumbing with zero API calls, plus **live Grok API mode** with HTTPS enforcement, retry backoff on `429/502/503/504`, and automatic secret redaction.
- **Native stdio MCP server** exposing 5 sandboxed tools (`list_eval_suites`, `validate_eval_suite`, `run_eval_suite`, `check_json_contract`, `diff_eval_runs`) so Grok Build or any JSON-RPC 2.0 MCP client can run and compare evaluations directly during coding sessions.
- **Zero mandatory runtime dependencies** — pure Python 3.10+ standard library (`urllib`, `json`, `concurrent.futures`, `argparse`).

## Installation

```bash
pip install -e .
```

For running the test suite:

```bash
pip install -e ".[dev]"
```

## CLI Quickstart

```bash
# 1. Scaffold a starter evaluation suite (.json or .yaml)
grok-eval init suites/my_suite.json

# 2. Validate suite syntax and assertion schema statically
grok-eval validate examples/coding_assistant_suite.json

# 3. Run offline in CI / local dev with deterministic mock responses (add --stream for TTFT)
grok-eval run examples/coding_assistant_suite.json --mock --stream --fail-under 1.0 --report report.md --json-out baseline.json

# 4. Run live against xAI's Grok API with SSE streaming TTFT
export XAI_API_KEY="<YOUR_XAI_API_KEY>"
grok-eval run examples/structured_extraction_suite.yaml \
  --model grok-3-mini \
  --stream \
  --workers 4 \
  --fail-under 1.0 \
  --report eval_report.md \
  --json-out candidate.json

# 5. Compare two runs and fail CI on pass/latency/TTFT/cost regressions
grok-eval diff baseline.json candidate.json \
  --fail-on-regression \
  --max-latency-regression-pct 15 \
  --max-ttft-regression-pct 20 \
  --max-cost-regression-pct 10 \
  --report diff_report.md
```

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `XAI_API_KEY` | *(required in live mode)* | xAI API key sent as `Authorization: Bearer ...` (never echoed in errors). |
| `XAI_BASE_URL` | `https://api.x.ai/v1` | HTTPS endpoint base URL (`http://` is rejected unless `--allow-insecure-local` is explicitly passed for `localhost`/`127.0.0.1`). |

## MCP Integration (Grok Build & JSON-RPC 2.0 Clients)

Start the stdio MCP server scoped to your repository root:

```bash
grok-eval mcp --workspace .
# or via the dedicated entrypoint:
grok-eval-mcp --workspace .
```

Example MCP client configuration snippet:

```json
{
  "mcpServers": {
    "grok-eval": {
      "command": "grok-eval-mcp",
      "args": ["--workspace", "."],
      "env": {
        "XAI_API_KEY": "${XAI_API_KEY}"
      }
    }
  }
}
```

### Exposed MCP Tools

| Tool | Description |
| :--- | :--- |
| `list_eval_suites` | Discovers valid `.json`/`.yaml`/`.yml` suites inside the sandboxed workspace root (path traversal blocked). |
| `validate_eval_suite` | Statically parses and validates a suite file inside the workspace. |
| `run_eval_suite` | Executes a suite in `mock` or `live` mode (with optional `stream: true` for TTFT) and returns structured metrics + Markdown report. |
| `check_json_contract` | Validates any raw model text (including fenced ```` ```json ```` blocks) against JSON schema, regex, substring, TTFT, latency, and cost assertions. |
| `diff_eval_runs` | Compares baseline and candidate JSON reports inside the sandboxed workspace and flags pass, latency, TTFT, and cost regressions. |

## Suite Format Reference

Suites can be written in `.json` or `.yaml`/`.yml`:

```yaml
name: structured-extraction-suite
description: Entity extraction contract checks
default_model: grok-3-mini
system_prompt: Return strict JSON only.
temperature: 0.0
pricing:
  grok-3-mini:
    input_per_1m_usd: 0.30
    output_per_1m_usd: 0.50
cases:
  - id: incident_alert_parse
    prompt: "Extract service and severity as JSON."
    assertions:
      required_keys: [service, severity]
      field_types:
        service: str
        severity: str
      enum_values:
        severity: [P0, P1, P2, P3]
      contains: ["service"]
      not_contains: ["UNKNOWN"]
      regex: ["^\\{"]
      max_latency_ms: 4000
      max_ttft_ms: 800
      max_cost_usd: 0.02
    mock_response: '{"service": "payments-api", "severity": "P1"}'
```

Supported `field_types`: `str`, `int` (strictly excludes booleans), `float` (`int` or `float`, excluding booleans), `bool`, `list`, `dict`. Nested keys support dot notation (e.g. `meta.version`).

> **Note on pricing:** Built-in per-1M-token rates in `models.py` are configurable estimates for regression budgeting. Override them per suite via the top-level `pricing` mapping whenever billing rates change.

## Running Tests

```bash
pytest -v
```

## License

MIT License — see [LICENSE](LICENSE).
