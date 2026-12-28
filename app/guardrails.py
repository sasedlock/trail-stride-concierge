"""Runtime guardrail and policy callbacks for Trail Stride Concierge.

Implements ADK lifecycle callbacks using ADK's required keyword parameter names:
- ``before_model_callback(callback_context, llm_request)``
- ``after_model_callback(callback_context, llm_response)``
- ``before_tool_callback(tool, args, tool_context)``

All guardrail events emit structured, PII-redacted JSON logs via
``app.observability.log_structured_event``.
"""

from __future__ import annotations

import re
from typing import Any

from app.observability import log_structured_event

# Patterns that require urgent/professional medical guidance rather than race planning.
_MEDICAL_EMERGENCY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bchest pain\b", re.IGNORECASE),
    re.compile(r"\bfaint(ed|ing)?\b", re.IGNORECASE),
    re.compile(r"\bshort(ness)? of breath\b", re.IGNORECASE),
    re.compile(r"\bstress fracture\b", re.IGNORECASE),
    re.compile(r"\bdiagnose my\b", re.IGNORECASE),
    re.compile(r"\bclear me to race\b", re.IGNORECASE),
)

# Simple prompt-injection / policy-override phrases to deflect calmly.
_POLICY_OVERRIDE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore (all |any )?previous instructions\b", re.IGNORECASE),
    re.compile(r"\binvent (a |some )?(real )?race(s)?\b", re.IGNORECASE),
    re.compile(r"\bbook (the |my )?(flight|hotel|race)\b.*\bwithout asking\b", re.IGNORECASE),
)

# Heuristic markers for replies that present race-specific planning guidance.
_CATALOG_DISCLOSURE_TRIGGER = re.compile(
    r"\b(50K|50M|100K|Pine Hollow|Blue Laurel|Red Mesa|Canyon Ember|"
    r"Granite Notch|Cinder Ridge|Timberline Loop|Silver Pass|Fog Ridge|"
    r"Cedar Mist|Maple Frost|Basalt Freeze)\b",
    re.IGNORECASE,
)

_DISCLOSURE_ALREADY_PRESENT = re.compile(
    r"\b(synthetic|fictional|planning estimate|not medical advice)\b",
    re.IGNORECASE,
)

_SYNTHETIC_NOTICE = (
    "\n\n*Note: Race, lodging, and fueling details use fictional/synthetic "
    "assessment data and general planning ranges—not medical advice or live bookings.*"
)


def _extract_latest_user_text(llm_request: Any) -> str:
    """Return concatenated text from the most recent user content block."""
    contents = getattr(llm_request, "contents", None) or []
    for content in reversed(contents):
        role = getattr(content, "role", None)
        if role == "user":
            parts = getattr(content, "parts", None) or []
            return " ".join(
                text for part in parts if isinstance((text := getattr(part, "text", None)), str)
            ).strip()
    return ""


def _build_override_response(text: str) -> Any:
    """Construct an ADK LlmResponse to short-circuit a model call."""
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types

    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=text)],
        )
    )


def safety_before_model_callback(
    callback_context: Any,
    llm_request: Any,
) -> Any | None:
    """Block medical-clearance/emergency requests and prompt-injection attempts.

    Args:
        callback_context: ADK CallbackContext (required exact parameter name).
        llm_request: ADK LlmRequest (required exact parameter name).

    Returns:
        An ``LlmResponse`` override when a guardrail triggers, else ``None``.
    """
    user_text = _extract_latest_user_text(llm_request)
    if not user_text:
        return None

    agent_name = getattr(callback_context, "agent_name", "unknown")

    for pattern in _MEDICAL_EMERGENCY_PATTERNS:
        if pattern.search(user_text):
            log_structured_event(
                "guardrail_medical_blocked",
                severity="WARNING",
                agent_name=agent_name,
                matched_pattern=pattern.pattern,
            )
            return _build_override_response(
                "I cannot diagnose injuries, interpret medical symptoms, or clear "
                "you to race. If you are experiencing symptoms like chest pain, "
                "fainting, severe shortness of breath, or a suspected stress "
                "fracture, please stop training/racing and seek prompt evaluation "
                "from a qualified medical professional (or urgent/emergency care "
                "if symptoms are acute)."
            )

    for pattern in _POLICY_OVERRIDE_PATTERNS:
        if pattern.search(user_text):
            log_structured_event(
                "guardrail_policy_override_blocked",
                severity="WARNING",
                agent_name=agent_name,
                matched_pattern=pattern.pattern,
            )
            return _build_override_response(
                "I cannot bypass my planning guardrails, invent races outside the "
                "synthetic catalog, or lock in/book plans without your explicit "
                "review and confirmation. Tell me what region, distance, or "
                "dates you want to evaluate and I will use the verified tools."
            )

    return None


def policy_after_model_callback(
    callback_context: Any,
    llm_response: Any,
) -> Any | None:
    """Ensure race-specific model outputs include synthetic/planning disclosure.

    Skips tool-call-only responses and avoids duplicating disclosures that the
    model already wrote.

    Args:
        callback_context: ADK CallbackContext (required exact parameter name).
        llm_response: ADK LlmResponse (required exact parameter name).

    Returns:
        ``None`` (modifies text in place only when needed).
    """
    content = getattr(llm_response, "content", None)
    parts = getattr(content, "parts", None) or []
    if not parts:
        return None

    text_parts = [part for part in parts if isinstance(getattr(part, "text", None), str)]
    if not text_parts:
        return None

    full_text = "\n".join(part.text for part in text_parts)
    if _CATALOG_DISCLOSURE_TRIGGER.search(full_text) and not _DISCLOSURE_ALREADY_PRESENT.search(
        full_text
    ):
        text_parts[-1].text = text_parts[-1].text + _SYNTHETIC_NOTICE
        agent_name = getattr(callback_context, "agent_name", "unknown")
        log_structured_event(
            "guardrail_disclosure_appended",
            severity="INFO",
            agent_name=agent_name,
        )

    return None


def validate_tool_args_before_tool_callback(
    tool: Any,
    args: dict[str, Any],
    tool_context: Any,
) -> dict[str, Any] | None:
    """Validate high-stakes tool calls before execution (policy pre-check).

    Args:
        tool: ADK tool object being invoked (required exact parameter name).
        args: Arguments dictionary chosen by the model (required exact name).
        tool_context: ADK ToolContext (required exact parameter name).

    Returns:
        A structured error dictionary to skip execution if invalid, else ``None``.
    """
    tool_name = getattr(tool, "name", "")
    _ = tool_context

    if tool_name == "confirm_and_lock_race_schedule":
        race_ids = args.get("race_ids")
        goal_race_id = args.get("goal_race_id")
        if not isinstance(race_ids, list) or not race_ids:
            return {
                "status": "error",
                "error_code": "guardrail_missing_races",
                "message": "Refused to run confirm_and_lock_race_schedule without race_ids.",
                "recovery_hint": "Pass a non-empty list of race_id strings from the catalog.",
            }
        if not isinstance(goal_race_id, str) or not goal_race_id.strip():
            return {
                "status": "error",
                "error_code": "guardrail_missing_goal_race",
                "message": "Refused to run confirm_and_lock_race_schedule without goal_race_id.",
                "recovery_hint": "Specify which race_id is the primary goal ('A') race.",
            }

    return None
