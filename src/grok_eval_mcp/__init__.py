"""grok-eval-mcp: Zero-dependency CLI & stdio MCP server for Grok API evaluations."""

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

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AssertionSpec",
    "CaseResult",
    "ContractCheckResult",
    "DEFAULT_PRICING_REGISTRY",
    "EvalCase",
    "EvalSuite",
    "ModelPricing",
    "SuiteReport",
    "SuiteValidationError",
    "evaluate_assertions",
    "extract_json",
    "load_suite",
    "load_suite_from_text",
    "resolve_model_pricing",
]
