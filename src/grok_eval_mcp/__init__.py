"""grok-eval-mcp: Zero-dependency CLI & stdio MCP server for Grok API evaluations."""

from grok_eval_mcp._version import __version__
from grok_eval_mcp.diff import (
    CaseDiff,
    ReportDiffError,
    RunDiff,
    diff_reports,
    load_report_json,
    render_diff_markdown,
    render_diff_terminal,
)
from grok_eval_mcp.models import (
    DEFAULT_PRICING_REGISTRY,
    AssertionSpec,
    CaseResult,
    EvalCase,
    EvalSuite,
    ModelPricing,
    SuiteReport,
    resolve_model_pricing,
)
from grok_eval_mcp.schema_validator import ContractCheckResult, evaluate_assertions, extract_json
from grok_eval_mcp.suite_loader import SuiteValidationError, load_suite, load_suite_from_text

__all__ = [
    "__version__",
    "AssertionSpec",
    "CaseDiff",
    "CaseResult",
    "ContractCheckResult",
    "DEFAULT_PRICING_REGISTRY",
    "EvalCase",
    "EvalSuite",
    "ModelPricing",
    "ReportDiffError",
    "RunDiff",
    "SuiteReport",
    "SuiteValidationError",
    "diff_reports",
    "evaluate_assertions",
    "extract_json",
    "load_report_json",
    "load_suite",
    "load_suite_from_text",
    "render_diff_markdown",
    "render_diff_terminal",
    "resolve_model_pricing",
]
