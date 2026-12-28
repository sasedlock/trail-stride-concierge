"""Structured JSON logging, PII redaction, intent/outcome tracking, and OTel tracing.

Provides ADK-compatible callback wrappers that record:
- Explicit OpenTelemetry spans around model calls and tool executions.
- Intent (before execution) and outcome (after execution, with duration_ms).
- Single-line structured JSON logs linked to active trace_id / span_id.
- Recursive PII scrubbing before payloads reach logs.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

try:
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode

    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - fallback when OTel is absent in minimal envs
    trace = None  # type: ignore[assignment]
    Status = None  # type: ignore[assignment]
    StatusCode = None  # type: ignore[assignment]
    _OTEL_AVAILABLE = False

LOGGER_NAME = "trail_stride_concierge"

# Dict keys whose values are always masked before logging.
_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "email",
        "email_address",
        "phone",
        "phone_number",
        "mobile",
        "address",
        "street_address",
        "home_address",
        "ssn",
        "password",
        "passwd",
        "secret",
        "api_key",
        "token",
        "authorization",
        "credit_card",
        "card_number",
    }
)

# Order matters: match more specific patterns (SSN, card, email) before generic phone.
_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    (
        re.compile(r"\b(?:\d[ -]?){13,19}\b"),
        "[REDACTED_CARD]",
    ),
    (
        re.compile(
            r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
        ),
        "[REDACTED_PHONE]",
    ),
    (
        re.compile(
            r"\b\d{1,5}\s+[A-Za-z0-9.'-]+(?:\s+[A-Za-z0-9.'-]+){0,3}\s+"
            r"(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Ln|Lane|Dr|Drive|Way|Ct|Court)\.?\b",
            re.IGNORECASE,
        ),
        "[REDACTED_ADDRESS]",
    ),
)

_STATE_LOCK = threading.Lock()
_IN_FLIGHT_TOOLS: dict[tuple[str, str, str], deque[tuple[float, Any]]] = {}
_IN_FLIGHT_MODELS: dict[tuple[str, str], deque[tuple[float, Any]]] = {}


def redact_pii(value: Any, *, max_str_len: int = 500) -> Any:
    """Recursively scrub common PII and secrets from strings, lists, and dicts.

    Preserves non-sensitive trail-running identifiers (such as race IDs like
    ``red-mesa-50k-2027`` and ISO dates like ``2027-05-15``).

    Args:
        value: Arbitrary JSON-like object to sanitize before logging.
        max_str_len: Maximum characters preserved per string field to prevent
            oversized log lines.

    Returns:
        A sanitized copy safe to emit in structured JSON logs.
    """
    if isinstance(value, str):
        scrubbed = value
        for pattern, replacement in _PII_PATTERNS:
            scrubbed = pattern.sub(replacement, scrubbed)
        if len(scrubbed) > max_str_len:
            return scrubbed[:max_str_len] + "...[truncated]"
        return scrubbed
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if key_str.strip().lower() in _SENSITIVE_KEYS:
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = redact_pii(item, max_str_len=max_str_len)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [redact_pii(item, max_str_len=max_str_len) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_pii(str(value), max_str_len=max_str_len)


def _current_trace_fields(span: Any | None = None) -> dict[str, str | None]:
    """Extract OTel trace_id and span_id hex strings when a valid span exists."""
    if not _OTEL_AVAILABLE:
        return {"trace_id": None, "span_id": None}
    active_span = span if span is not None else trace.get_current_span()
    span_context = active_span.get_span_context() if active_span is not None else None
    if span_context is not None and span_context.is_valid:
        return {
            "trace_id": format(span_context.trace_id, "032x"),
            "span_id": format(span_context.span_id, "016x"),
        }
    return {"trace_id": None, "span_id": None}


def _get_tracer() -> Any | None:
    """Return the OpenTelemetry tracer for this application when available."""
    if not _OTEL_AVAILABLE:
        return None
    return trace.get_tracer(LOGGER_NAME)


def _start_span(name: str, attributes: dict[str, Any]) -> Any | None:
    """Start an explicit OpenTelemetry span with safe scalar attributes."""
    tracer = _get_tracer()
    if tracer is None:
        return None
    span = tracer.start_span(name)
    for key, value in attributes.items():
        if isinstance(value, (str, int, float, bool)):
            span.set_attribute(key, value)
    return span


def _finish_span(
    span: Any | None,
    *,
    status: str,
    duration_ms: float,
    error_code: str | None = None,
) -> None:
    """Attach outcome metadata and close an OpenTelemetry span."""
    if span is None:
        return
    span.set_attribute("outcome.status", status)
    span.set_attribute("outcome.duration_ms", round(duration_ms, 2))
    if error_code:
        span.set_attribute("outcome.error_code", error_code)
    if _OTEL_AVAILABLE and Status is not None and StatusCode is not None:
        is_error = status in {"error", "blocked_by_guardrail"}
        span.set_status(
            Status(StatusCode.ERROR if is_error else StatusCode.OK, error_code or status)
        )
    span.end()


class JsonLogFormatter(logging.Formatter):
    """Format Python log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", record.getMessage()),
            "message": redact_pii(record.getMessage()),
        }
        trace_fields = getattr(record, "trace_fields", None)
        if isinstance(trace_fields, dict):
            payload.update(trace_fields)
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(redact_pii(extra_fields))
        return json.dumps(payload, default=str, ensure_ascii=True)


def configure_structured_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the application logger with JSON formatting exactly once."""
    app_logger = logging.getLogger(LOGGER_NAME)
    app_logger.setLevel(level)
    if not any(isinstance(handler.formatter, JsonLogFormatter) for handler in app_logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        app_logger.addHandler(handler)
    app_logger.propagate = False
    return app_logger


def log_structured_event(
    event: str,
    *,
    severity: str = "INFO",
    span: Any | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Emit a PII-redacted structured JSON log entry and return its payload."""
    app_logger = configure_structured_logging()
    level = getattr(logging, severity.upper(), logging.INFO)
    trace_fields = _current_trace_fields(span)
    sanitized_fields = redact_pii(fields)
    app_logger.log(
        level,
        event,
        extra={
            "event": event,
            "trace_fields": trace_fields,
            "extra_fields": sanitized_fields,
        },
    )
    return {"event": event, "severity": severity.upper(), **trace_fields, **sanitized_fields}


def _context_ids(context: Any) -> tuple[str, str, str | None]:
    """Safely extract (agent_name, invocation_id, session_id) from ADK contexts."""
    agent_name = str(getattr(context, "agent_name", "unknown"))
    invocation_id = str(getattr(context, "invocation_id", "local"))
    session = getattr(context, "session", None)
    session_id = getattr(session, "id", None) if session is not None else None
    if session_id is None:
        raw_sid = getattr(context, "session_id", None)
        session_id = str(raw_sid) if raw_sid is not None else None
    return agent_name, invocation_id, session_id


def _latest_user_text_preview(llm_request: Any) -> str:
    """Extract a redacted preview of the newest user turn for intent logging."""
    contents = getattr(llm_request, "contents", None) or []
    for content in reversed(contents):
        if getattr(content, "role", None) == "user":
            parts = getattr(content, "parts", None) or []
            raw = " ".join(
                text for part in parts if isinstance((text := getattr(part, "text", None)), str)
            ).strip()
            return redact_pii(raw, max_str_len=240)
    return ""


def _summarize_tool_response(tool_response: Any) -> dict[str, Any]:
    """Build a compact, PII-redacted summary of a tool result for outcome logs."""
    if isinstance(tool_response, dict):
        summary: dict[str, Any] = {
            "status": str(tool_response.get("status", "ok")),
        }
        if "error_code" in tool_response and tool_response["error_code"]:
            summary["error_code"] = str(tool_response["error_code"])
        if "match_count" in tool_response:
            summary["match_count"] = tool_response["match_count"]
        if "confirmation_token" in tool_response and tool_response["confirmation_token"]:
            summary["confirmation_token"] = str(tool_response["confirmation_token"])
        if "message" in tool_response:
            summary["message"] = redact_pii(str(tool_response["message"]), max_str_len=240)
        return summary
    return {"status": "ok", "result_preview": redact_pii(tool_response, max_str_len=240)}


def make_before_model_callback(guardrail_fn: Any) -> Any:
    """Wrap a before-model guardrail with OTel tracing and intent logging."""

    def observed_before_model_callback(
        callback_context: Any,
        llm_request: Any,
    ) -> Any | None:
        agent_name, invocation_id, session_id = _context_ids(callback_context)
        span = _start_span(
            f"llm.generate.{agent_name}",
            {
                "gen_ai.agent.name": agent_name,
                "invocation.id": invocation_id,
                "session.id": session_id or "",
            },
        )
        start_time = time.monotonic()
        with _STATE_LOCK:
            _IN_FLIGHT_MODELS.setdefault((agent_name, invocation_id), deque()).append(
                (start_time, span)
            )

        log_structured_event(
            "model_intent",
            span=span,
            agent_name=agent_name,
            invocation_id=invocation_id,
            session_id=session_id,
            intent="generate_model_response",
            user_prompt_preview=_latest_user_text_preview(llm_request),
        )

        override = guardrail_fn(callback_context=callback_context, llm_request=llm_request)
        if override is not None:
            with _STATE_LOCK:
                queue = _IN_FLIGHT_MODELS.get((agent_name, invocation_id))
                if queue:
                    start_time, span = queue.pop()
            duration_ms = (time.monotonic() - start_time) * 1000.0
            log_structured_event(
                "model_outcome",
                severity="WARNING",
                span=span,
                agent_name=agent_name,
                invocation_id=invocation_id,
                session_id=session_id,
                status="blocked_by_guardrail",
                duration_ms=round(duration_ms, 2),
            )
            _finish_span(
                span,
                status="blocked_by_guardrail",
                duration_ms=duration_ms,
                error_code="guardrail_override",
            )
            return override

        return None

    return observed_before_model_callback


def make_after_model_callback(policy_fn: Any) -> Any:
    """Wrap an after-model policy callback with outcome logging and span close."""

    def observed_after_model_callback(
        callback_context: Any,
        llm_response: Any,
    ) -> Any | None:
        agent_name, invocation_id, session_id = _context_ids(callback_context)
        result = policy_fn(callback_context=callback_context, llm_response=llm_response)

        span: Any | None = None
        duration_ms = 0.0
        with _STATE_LOCK:
            queue = _IN_FLIGHT_MODELS.get((agent_name, invocation_id))
            if queue:
                start_time, span = queue.popleft()
                duration_ms = (time.monotonic() - start_time) * 1000.0

        log_structured_event(
            "model_outcome",
            span=span,
            agent_name=agent_name,
            invocation_id=invocation_id,
            session_id=session_id,
            status="ok",
            duration_ms=round(duration_ms, 2),
        )
        _finish_span(span, status="ok", duration_ms=duration_ms)
        return result

    return observed_after_model_callback


def make_before_tool_callback(guardrail_fn: Any) -> Any:
    """Wrap a before-tool guardrail with OTel tracing and intent logging."""

    def observed_before_tool_callback(
        tool: Any,
        args: dict[str, Any],
        tool_context: Any,
    ) -> dict[str, Any] | None:
        tool_name = str(getattr(tool, "name", "unknown_tool"))
        agent_name, invocation_id, session_id = _context_ids(tool_context)
        span = _start_span(
            f"tool.{tool_name}",
            {
                "gen_ai.agent.name": agent_name,
                "gen_ai.tool.name": tool_name,
                "invocation.id": invocation_id,
                "session.id": session_id or "",
            },
        )
        start_time = time.monotonic()
        key = (agent_name, invocation_id, tool_name)
        with _STATE_LOCK:
            _IN_FLIGHT_TOOLS.setdefault(key, deque()).append((start_time, span))

        log_structured_event(
            "tool_intent",
            span=span,
            agent_name=agent_name,
            invocation_id=invocation_id,
            session_id=session_id,
            tool_name=tool_name,
            intent=f"call_tool:{tool_name}",
            args=redact_pii(args),
        )

        blocked = guardrail_fn(tool=tool, args=args, tool_context=tool_context)
        if blocked is not None:
            with _STATE_LOCK:
                queue = _IN_FLIGHT_TOOLS.get(key)
                if queue:
                    start_time, span = queue.pop()
            duration_ms = (time.monotonic() - start_time) * 1000.0
            error_code = str(blocked.get("error_code", "guardrail_blocked"))
            log_structured_event(
                "tool_outcome",
                severity="WARNING",
                span=span,
                agent_name=agent_name,
                invocation_id=invocation_id,
                session_id=session_id,
                tool_name=tool_name,
                status="blocked_by_guardrail",
                error_code=error_code,
                duration_ms=round(duration_ms, 2),
                outcome_summary=_summarize_tool_response(blocked),
            )
            _finish_span(
                span,
                status="blocked_by_guardrail",
                duration_ms=duration_ms,
                error_code=error_code,
            )
            return blocked

        return None

    return observed_before_tool_callback


def observed_after_tool_callback(
    tool: Any,
    args: dict[str, Any],
    tool_context: Any,
    tool_response: dict[str, Any],
) -> dict[str, Any] | None:
    """Log actual tool outcome, redact payloads, and close the active OTel span.

    Args:
        tool: ADK tool object that just ran (required exact parameter name).
        args: Arguments passed into the tool (required exact parameter name).
        tool_context: ADK ToolContext (required exact parameter name).
        tool_response: Raw response dict returned by the tool (required name).

    Returns:
        ``None`` so the original tool response flows back to the LLM unchanged.
    """
    _ = args
    tool_name = str(getattr(tool, "name", "unknown_tool"))
    agent_name, invocation_id, session_id = _context_ids(tool_context)
    key = (agent_name, invocation_id, tool_name)

    span: Any | None = None
    duration_ms = 0.0
    with _STATE_LOCK:
        queue = _IN_FLIGHT_TOOLS.get(key)
        if queue:
            start_time, span = queue.popleft()
            duration_ms = (time.monotonic() - start_time) * 1000.0

    summary = _summarize_tool_response(tool_response)
    status = str(summary.get("status", "ok"))
    error_code = summary.get("error_code")
    severity = "WARNING" if status in {"error", "blocked_by_safety_checks"} else "INFO"

    log_structured_event(
        "tool_outcome",
        severity=severity,
        span=span,
        agent_name=agent_name,
        invocation_id=invocation_id,
        session_id=session_id,
        tool_name=tool_name,
        status=status,
        error_code=error_code,
        duration_ms=round(duration_ms, 2),
        outcome_summary=summary,
    )
    _finish_span(span, status=status, duration_ms=duration_ms, error_code=error_code)
    return None
