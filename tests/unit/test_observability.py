"""Unit tests for structured JSON logging, PII redaction, intent/outcome, and OTel hooks."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

from app import observability


def test_redact_pii_masks_sensitive_data_and_preserves_race_ids() -> None:
    sample = {
        "race_id": "red-mesa-50k-2027",
        "race_date": "2027-05-15",
        "email": "runner@example.com",
        "api_key": "super-secret-value",
        "note": (
            "Reach me at runner@example.com or (555) 123-4567, "
            "SSN 123-45-6789, card 4111-1111-1111-1111, "
            "742 Evergreen Terrace Rd."
        ),
    }
    scrubbed = observability.redact_pii(sample)
    assert scrubbed["race_id"] == "red-mesa-50k-2027"
    assert scrubbed["race_date"] == "2027-05-15"
    assert scrubbed["email"] == "[REDACTED]"
    assert scrubbed["api_key"] == "[REDACTED]"
    assert "runner@example.com" not in scrubbed["note"]
    assert "555" not in scrubbed["note"]
    assert "123-45-6789" not in scrubbed["note"]
    assert "4111" not in scrubbed["note"]
    assert "Evergreen" not in scrubbed["note"]


def test_json_log_formatter_emits_valid_redacted_json() -> None:
    formatter = observability.JsonLogFormatter()
    record = logging.LogRecord(
        name=observability.LOGGER_NAME,
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="tool_intent",
        args=(),
        exc_info=None,
    )
    record.event = "tool_intent"
    record.trace_fields = {"trace_id": "0" * 32, "span_id": "1" * 16}
    record.extra_fields = {"email": "a@b.com", "tool_name": "search_trail_races_by_region"}

    line = formatter.format(record)
    parsed = json.loads(line)
    assert parsed["event"] == "tool_intent"
    assert parsed["severity"] == "INFO"
    assert parsed["trace_id"] == "0" * 32
    assert parsed["span_id"] == "1" * 16
    assert parsed["email"] == "[REDACTED]"
    assert parsed["tool_name"] == "search_trail_races_by_region"


def test_tool_intent_and_outcome_capture_with_redaction() -> None:
    events: list[dict] = []

    def fake_log(event: str, *, severity: str = "INFO", span=None, **fields):
        payload = {"event": event, "severity": severity, **fields}
        events.append(payload)
        return payload

    before = observability.make_before_tool_callback(lambda tool, args, tool_context: None)
    tool = SimpleNamespace(name="search_race_travel_and_lodging")
    ctx = SimpleNamespace(agent_name="race_logistics_agent", invocation_id="inv-1", session_id="s-1")

    with patch.object(observability, "log_structured_event", side_effect=fake_log):
        assert before(
            tool=tool,
            args={"race_id": "red-mesa-50k-2027", "email": "secret@example.com"},
            tool_context=ctx,
        ) is None
        assert observability.observed_after_tool_callback(
            tool=tool,
            args={"race_id": "red-mesa-50k-2027"},
            tool_context=ctx,
            tool_response={"status": "ok", "match_count": 2},
        ) is None

    assert [e["event"] for e in events] == ["tool_intent", "tool_outcome"]
    assert events[0]["args"]["race_id"] == "red-mesa-50k-2027"
    assert events[0]["args"]["email"] == "[REDACTED]"
    assert events[1]["status"] == "ok"
    assert events[1]["duration_ms"] >= 0


def test_blocked_tool_logs_outcome_and_closes_span() -> None:
    events: list[dict] = []
    ended: list[str] = []

    class FakeSpan:
        def set_attribute(self, key, value):
            return None

        def set_status(self, status):
            return None

        def end(self):
            ended.append("ended")

    def fake_log(event: str, *, severity: str = "INFO", span=None, **fields):
        payload = {"event": event, "severity": severity, **fields}
        events.append(payload)
        return payload

    before = observability.make_before_tool_callback(
        lambda tool, args, tool_context: {
            "status": "error",
            "error_code": "guardrail_missing_races",
            "message": "blocked",
        }
    )
    tool = SimpleNamespace(name="confirm_and_lock_race_schedule")
    ctx = SimpleNamespace(agent_name="trail_stride_concierge", invocation_id="inv-2", session_id="s-2")

    with (
        patch.object(observability, "_start_span", return_value=FakeSpan()),
        patch.object(observability, "log_structured_event", side_effect=fake_log),
    ):
        result = before(tool=tool, args={"race_ids": []}, tool_context=ctx)

    assert result is not None
    assert result["error_code"] == "guardrail_missing_races"
    assert [e["event"] for e in events] == ["tool_intent", "tool_outcome"]
    assert events[1]["status"] == "blocked_by_guardrail"
    assert ended == ["ended"]


def test_model_intent_and_outcome_capture() -> None:
    events: list[dict] = []

    def fake_log(event: str, *, severity: str = "INFO", span=None, **fields):
        payload = {"event": event, "severity": severity, **fields}
        events.append(payload)
        return payload

    before = observability.make_before_model_callback(
        lambda callback_context, llm_request: None
    )
    after = observability.make_after_model_callback(
        lambda callback_context, llm_response: None
    )
    ctx = SimpleNamespace(agent_name="training_periodization_agent", invocation_id="inv-3", session_id="s-3")
    req = SimpleNamespace(
        contents=[
            SimpleNamespace(
                role="user",
                parts=[SimpleNamespace(text="Email me at test@example.com for my 50K plan.")],
            )
        ]
    )
    resp = SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(text="ok")]))

    with patch.object(observability, "log_structured_event", side_effect=fake_log):
        assert before(callback_context=ctx, llm_request=req) is None
        assert after(callback_context=ctx, llm_response=resp) is None

    assert [e["event"] for e in events] == ["model_intent", "model_outcome"]
    assert "test@example.com" not in events[0]["user_prompt_preview"]
    assert events[1]["status"] == "ok"
