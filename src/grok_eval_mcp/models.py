"""Data models and configurable cost estimation registry for grok-eval-mcp."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SUPPORTED_FIELD_TYPES: frozenset[str] = frozenset(
    {"str", "int", "float", "bool", "list", "dict"}
)


@dataclass(frozen=True)
class ModelPricing:
    """USD token pricing per 1,000,000 tokens (configurable estimates)."""

    input_per_1m_usd: float
    output_per_1m_usd: float

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Compute estimated USD cost for a single completion."""
        prompt_cost = (max(0, prompt_tokens) / 1_000_000.0) * self.input_per_1m_usd
        completion_cost = (
            max(0, completion_tokens) / 1_000_000.0
        ) * self.output_per_1m_usd
        return round(prompt_cost + completion_cost, 8)


# Built-in default pricing estimates (USD per 1M tokens).
# These are configurable defaults for budgeting and regression tracking;
# always override in suite config or runtime options when exact billing rates change.
DEFAULT_PRICING_REGISTRY: dict[str, ModelPricing] = {
    "grok-4": ModelPricing(input_per_1m_usd=3.00, output_per_1m_usd=15.00),
    "grok-4-fast": ModelPricing(input_per_1m_usd=0.20, output_per_1m_usd=0.50),
    "grok-3": ModelPricing(input_per_1m_usd=3.00, output_per_1m_usd=15.00),
    "grok-3-fast": ModelPricing(input_per_1m_usd=5.00, output_per_1m_usd=25.00),
    "grok-3-mini": ModelPricing(input_per_1m_usd=0.30, output_per_1m_usd=0.50),
    "grok-3-mini-fast": ModelPricing(input_per_1m_usd=0.60, output_per_1m_usd=4.00),
    "grok-2": ModelPricing(input_per_1m_usd=2.00, output_per_1m_usd=10.00),
    "default": ModelPricing(input_per_1m_usd=3.00, output_per_1m_usd=15.00),
}


def resolve_model_pricing(
    model: str,
    overrides: dict[str, ModelPricing] | None = None,
) -> ModelPricing:
    """Resolve pricing for a model name with optional custom overrides."""
    normalized = model.strip().lower()
    if overrides:
        for key, pricing in overrides.items():
            if key.strip().lower() == normalized:
                return pricing

    if normalized in DEFAULT_PRICING_REGISTRY:
        return DEFAULT_PRICING_REGISTRY[normalized]

    # Prefix match for dated snapshots like "grok-3-mini-2025-..."
    for key in sorted(DEFAULT_PRICING_REGISTRY, key=len, reverse=True):
        if key != "default" and normalized.startswith(key):
            return DEFAULT_PRICING_REGISTRY[key]

    return DEFAULT_PRICING_REGISTRY["default"]


@dataclass
class AssertionSpec:
    """Contract and budget assertions evaluated against a single model output."""

    required_keys: list[str] = field(default_factory=list)
    field_types: dict[str, str] = field(default_factory=dict)
    contains: list[str] = field(default_factory=list)
    not_contains: list[str] = field(default_factory=list)
    regex: list[str] = field(default_factory=list)
    enum_values: dict[str, list[Any]] = field(default_factory=dict)
    max_latency_ms: float | None = None
    max_ttft_ms: float | None = None
    max_cost_usd: float | None = None
    json_required: bool = False

    def requires_json(self) -> bool:
        """Return True if any JSON-structural assertion is configured."""
        return bool(
            self.json_required
            or self.required_keys
            or self.field_types
            or self.enum_values
        )


@dataclass
class EvalCase:
    """Single prompt evaluation case."""

    id: str
    prompt: str
    system_prompt: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    assertions: AssertionSpec = field(default_factory=AssertionSpec)
    mock_response: str | None = None
    mock_latency_ms: float | None = None
    mock_ttft_ms: float | None = None
    mock_prompt_tokens: int | None = None
    mock_completion_tokens: int | None = None
    tags: list[str] = field(default_factory=list)


@dataclass
class EvalSuite:
    """Collection of evaluation cases with suite-level defaults."""

    name: str
    cases: list[EvalCase]
    description: str = ""
    default_model: str = "grok-3"
    system_prompt: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    pricing: dict[str, ModelPricing] = field(default_factory=dict)
    source_path: str | None = None


@dataclass
class CaseResult:
    """Outcome for a single evaluated case."""

    case_id: str
    passed: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    response_text: str
    parsed_json: Any = None
    failures: list[str] = field(default_factory=list)
    error: str | None = None
    ttft_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteReport:
    """Aggregated evaluation report for an EvalSuite run."""

    suite_name: str
    model: str
    mode: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    results: list[CaseResult] = field(default_factory=list)
    p50_ttft_ms: float | None = None
    p95_ttft_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "model": self.model,
            "mode": self.mode,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "failed_cases": self.failed_cases,
            "pass_rate": self.pass_rate,
            "p50_latency_ms": self.p50_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "p50_ttft_ms": self.p50_ttft_ms,
            "p95_ttft_ms": self.p95_ttft_ms,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "results": [r.to_dict() for r in self.results],
        }
