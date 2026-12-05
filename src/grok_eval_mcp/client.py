"""Stdlib HTTPS client for xAI's Grok API plus deterministic offline MockGrokClient."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from grok_eval_mcp._version import __version__
from grok_eval_mcp.models import EvalCase

DEFAULT_XAI_BASE_URL = "https://api.x.ai/v1"
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})
_LOCAL_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", flags=re.IGNORECASE)


class GrokClientError(RuntimeError):
    """Raised when a Grok API request fails or is misconfigured."""


@dataclass(frozen=True)
class ChatResponse:
    """Normalized completion response returned by live or mock clients."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    model: str
    ttft_ms: float | None = None


class CompletionClient(Protocol):
    """Protocol implemented by both GrokClient and MockGrokClient."""

    def complete(
        self,
        case: EvalCase,
        *,
        model: str,
        suite_system_prompt: str | None = None,
        default_temperature: float = 0.0,
        default_max_tokens: int | None = None,
        stream: bool = False,
    ) -> ChatResponse:
        ...


def validate_base_url(base_url: str, *, allow_insecure_local: bool = False) -> str:
    """Validate API base URL, enforcing HTTPS except for opted-in localhost."""
    cleaned = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if not parsed.scheme or not parsed.netloc:
        raise GrokClientError(f"Invalid XAI_BASE_URL: {base_url!r}")

    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https":
        return cleaned
    if scheme == "http" and allow_insecure_local and host in _LOCAL_HOSTS:
        return cleaned

    raise GrokClientError(
        f"Insecure or unsupported XAI_BASE_URL scheme '{scheme}' for host '{host}'. "
        "Use https:// (or pass allow_insecure_local=True for localhost only)."
    )


def redact_secret(text: str, secret: str | None = None) -> str:
    """Scrub API keys and Bearer tokens from error messages."""
    redacted = _BEARER_RE.sub(r"\1[REDACTED]", text)
    if secret and len(secret) >= 4:
        redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


class GrokClient:
    """Zero-dependency HTTPS client for xAI's OpenAI-compatible chat completions API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
        allow_insecure_local: bool = False,
        opener: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("XAI_API_KEY", "")
        if not resolved_key or not resolved_key.strip():
            raise GrokClientError(
                "XAI_API_KEY environment variable is required for live mode."
            )
        self._api_key = resolved_key.strip()
        raw_base = base_url if base_url is not None else os.environ.get(
            "XAI_BASE_URL", DEFAULT_XAI_BASE_URL
        )
        self.base_url = validate_base_url(
            raw_base, allow_insecure_local=allow_insecure_local
        )
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.backoff_seconds = max(0.0, backoff_seconds)
        self._opener = opener or urllib.request.urlopen
        self._sleep = sleep_fn
        self._clock = clock

    def complete(
        self,
        case: EvalCase,
        *,
        model: str,
        suite_system_prompt: str | None = None,
        default_temperature: float = 0.0,
        default_max_tokens: int | None = None,
        stream: bool = False,
    ) -> ChatResponse:
        messages: list[dict[str, str]] = []
        system_prompt = (
            case.system_prompt if case.system_prompt is not None else suite_system_prompt
        )
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": case.prompt})

        temperature = (
            case.temperature if case.temperature is not None else default_temperature
        )
        max_tokens = case.max_tokens if case.max_tokens is not None else default_max_tokens

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": f"grok-eval-mcp/{__version__}",
        }
        if stream:
            headers["Accept"] = "text/event-stream"

        last_error: str | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            start = self._clock()
            try:
                with self._opener(req, timeout=self.timeout_seconds) as resp:
                    if stream:
                        return self._parse_stream_response(resp, model=model, start=start)
                    raw = resp.read().decode("utf-8")
                latency_ms = (self._clock() - start) * 1000.0
                return self._parse_response(raw, model=model, latency_ms=latency_ms)
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    err_body = str(exc.reason)
                safe_detail = redact_secret(err_body, self._api_key)
                last_error = f"HTTP {exc.code}: {safe_detail}"
                if exc.code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    self._sleep(self.backoff_seconds * (2**attempt))
                    continue
                raise GrokClientError(last_error) from None
            except urllib.error.URLError as exc:
                safe_detail = redact_secret(str(exc.reason), self._api_key)
                last_error = f"Network error: {safe_detail}"
                if attempt < self.max_retries:
                    self._sleep(self.backoff_seconds * (2**attempt))
                    continue
                raise GrokClientError(last_error) from None

        raise GrokClientError(last_error or "Unknown Grok API error")

    def _parse_response(self, raw: str, *, model: str, latency_ms: float) -> ChatResponse:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GrokClientError(f"Malformed JSON from Grok API: {exc}") from None

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise GrokClientError("Grok API response missing 'choices'")
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        return ChatResponse(
            text=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 2),
            model=str(data.get("model") or model),
            ttft_ms=None,
        )

    def _parse_stream_response(
        self, resp: Any, *, model: str, start: float
    ) -> ChatResponse:
        content_parts: list[str] = []
        ttft_ms: float | None = None
        resolved_model = model
        usage: dict[str, Any] = {}
        chunk_count = 0

        for raw_line in resp:
            line = (
                raw_line.decode("utf-8", errors="replace").strip()
                if isinstance(raw_line, (bytes, bytearray))
                else str(raw_line).strip()
            )
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str:
                continue
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError as exc:
                raise GrokClientError(
                    redact_secret(
                        f"Malformed SSE chunk from Grok API: {exc} ({data_str[:120]})",
                        self._api_key,
                    )
                ) from None
            if not isinstance(chunk, dict):
                raise GrokClientError(
                    redact_secret(
                        f"Malformed SSE chunk from Grok API: expected object, got {type(chunk).__name__}",
                        self._api_key,
                    )
                )
            chunk_count += 1
            if chunk.get("model"):
                resolved_model = str(chunk["model"])
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta")
                if isinstance(delta, dict):
                    content = delta.get("content")
                    if isinstance(content, str) and len(content) > 0:
                        if ttft_ms is None:
                            ttft_ms = (self._clock() - start) * 1000.0
                        content_parts.append(content)

        if chunk_count == 0:
            raise GrokClientError("Empty or truncated SSE stream from Grok API")

        latency_ms = (self._clock() - start) * 1000.0
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        return ChatResponse(
            text="".join(content_parts),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 2),
            model=resolved_model,
            ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
        )


def _default_value_for_type(type_name: str) -> Any:
    return {
        "str": "ok",
        "int": 1,
        "float": 1.0,
        "bool": True,
        "list": ["item"],
        "dict": {"status": "ok"},
    }.get(type_name, "ok")


class MockGrokClient:
    """Deterministic offline client for CI pipelines and local suite development."""

    def __init__(self, *, default_latency_ms: float = 42.0) -> None:
        self.default_latency_ms = default_latency_ms

    def complete(
        self,
        case: EvalCase,
        *,
        model: str,
        suite_system_prompt: str | None = None,
        default_temperature: float = 0.0,
        default_max_tokens: int | None = None,
        stream: bool = False,
    ) -> ChatResponse:
        del suite_system_prompt, default_temperature, default_max_tokens

        if case.mock_response is not None:
            text = case.mock_response
        elif case.assertions.requires_json():
            payload: dict[str, Any] = {}
            for key in case.assertions.required_keys:
                payload[key] = "ok"
            for key, tname in case.assertions.field_types.items():
                payload[key] = _default_value_for_type(tname)
            for key, allowed in case.assertions.enum_values.items():
                payload[key] = allowed[0]
            text = json.dumps(payload, ensure_ascii=False)
        else:
            parts = list(case.assertions.contains) if case.assertions.contains else ["ok"]
            text = " ".join(parts)

        digest = int(hashlib.sha256(case.id.encode("utf-8")).hexdigest()[:4], 16)
        latency_ms = (
            case.mock_latency_ms
            if case.mock_latency_ms is not None
            else round(self.default_latency_ms + (digest % 25), 2)
        )
        prompt_tokens = (
            case.mock_prompt_tokens
            if case.mock_prompt_tokens is not None
            else max(12, len(case.prompt.split()) * 2)
        )
        completion_tokens = (
            case.mock_completion_tokens
            if case.mock_completion_tokens is not None
            else max(8, len(text.split()) * 2)
        )
        ttft_ms: float | None = None
        if stream:
            if case.mock_ttft_ms is not None:
                ttft_ms = case.mock_ttft_ms
            else:
                ttft_ms = round(
                    min(latency_ms, max(5.0, latency_ms * (0.25 + (digest % 20) / 100.0))),
                    2,
                )
        return ChatResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            model=model,
            ttft_ms=ttft_ms,
        )
