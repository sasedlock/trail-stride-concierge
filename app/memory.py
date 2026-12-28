"""History compaction helpers and asynchronous background memory consolidation.

Complements ADK's app-level ``EventsCompactionConfig`` (sliding-window event
summarization) with:
- Deterministic text-history compaction for oversized contexts.
- Non-blocking background consolidation of durable runner preferences via
  ``asyncio.create_task`` (with a daemon-thread fallback for sync runners).
- Active PII redaction via ``app.observability.redact_pii`` before any text is
  persisted into consolidated memory.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from typing import Any

from app.observability import _finish_span, _start_span, log_structured_event, redact_pii

_ORIGIN_STATE_PATTERN = re.compile(
    r"\b(?:live in|based in|from|flying from|driving from)\s+([A-Z]{2})\b"
)
_DISTANCE_PATTERN = re.compile(r"\b(10K|Half|25K|50K|50M|100K)\b", re.IGNORECASE)
_SWEAT_PATTERN = re.compile(r"\b(light|moderate|heavy)\s+sweat(?:er|ing| profile)?\b", re.IGNORECASE)
_LODGING_TIER_PATTERN = re.compile(r"\b(budget|mid|upscale)\s+(?:hotel|lodging|stay)\b", re.IGNORECASE)


def compact_text_history(
    messages: list[dict[str, str]],
    *,
    max_recent_turns: int = 6,
    max_summary_chars: int = 600,
) -> dict[str, Any]:
    """Compact older conversation turns into a bounded, PII-redacted digest.

    Keeps the newest ``max_recent_turns`` verbatim (still PII-scrubbed) and
    summarizes earlier turns into a single compact string so prompts stay within
    token budgets without losing key earlier decisions.

    Args:
        messages: Sequence of dicts containing ``role`` and ``text`` keys.
        max_recent_turns: Number of latest turns to keep intact (must be >= 1).
        max_summary_chars: Character ceiling for the compacted older-turn digest.

    Returns:
        Dict with ``summary`` (str | None), ``recent_messages`` (list),
        ``compacted_count`` (int), and ``original_count`` (int).
    """
    keep = max(1, max_recent_turns)
    original_count = len(messages)
    if original_count <= keep:
        return {
            "summary": None,
            "recent_messages": [
                {"role": m.get("role", "user"), "text": redact_pii(m.get("text", ""))}
                for m in messages
            ],
            "compacted_count": 0,
            "original_count": original_count,
        }

    older = messages[:-keep]
    recent = messages[-keep:]

    digest_parts: list[str] = []
    for entry in older:
        role = entry.get("role", "user")
        clean = str(redact_pii(entry.get("text", ""), max_str_len=120)).strip()
        if clean:
            digest_parts.append(f"{role}: {clean}")

    summary = " | ".join(digest_parts)
    if len(summary) > max_summary_chars:
        summary = summary[:max_summary_chars].rstrip() + "...[compacted]"

    return {
        "summary": summary or None,
        "recent_messages": [
            {"role": m.get("role", "user"), "text": redact_pii(m.get("text", ""))}
            for m in recent
        ],
        "compacted_count": len(older),
        "original_count": original_count,
    }


def extract_runner_preferences(text: str) -> dict[str, Any]:
    """Extract durable, non-sensitive trail-running preferences from scrubbed text."""
    scrubbed = str(redact_pii(text))
    prefs: dict[str, Any] = {}

    if state_match := _ORIGIN_STATE_PATTERN.search(scrubbed):
        prefs["origin_state"] = state_match.group(1).upper()

    distances = sorted({match.upper() for match in _DISTANCE_PATTERN.findall(scrubbed)})
    if distances:
        prefs["target_distances"] = distances

    if sweat_match := _SWEAT_PATTERN.search(scrubbed):
        prefs["sweat_profile"] = sweat_match.group(1).lower()

    if tier_match := _LODGING_TIER_PATTERN.search(scrubbed):
        prefs["preferred_lodging_tier"] = tier_match.group(1).lower()

    return prefs


class AsyncMemoryManager:
    """Schedules non-blocking background memory consolidation per session."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: dict[str, dict[str, Any]] = {}
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self._pending_threads: list[threading.Thread] = []

    def _consolidate_sync(
        self,
        session_id: str,
        agent_name: str,
        raw_text: str,
    ) -> dict[str, Any]:
        """Scrub PII, merge extracted preferences, and emit structured telemetry."""
        span = _start_span(
            "memory.consolidate",
            {
                "gen_ai.agent.name": agent_name,
                "session.id": session_id,
            },
        )
        start_time = time.monotonic()
        try:
            scrubbed = str(redact_pii(raw_text, max_str_len=500))
            extracted = extract_runner_preferences(scrubbed)
            with self._lock:
                record = self._store.setdefault(
                    session_id,
                    {"preferences": {}, "snippets": []},
                )
                if "target_distances" in extracted:
                    existing_distances = set(record["preferences"].get("target_distances", []))
                    existing_distances.update(extracted["target_distances"])
                    record["preferences"]["target_distances"] = sorted(existing_distances)
                for key, value in extracted.items():
                    if key != "target_distances":
                        record["preferences"][key] = value
                if scrubbed:
                    snippets = record["snippets"]
                    snippets.append(scrubbed)
                    # Bound stored snippets so memory itself never bloats unboundedly.
                    if len(snippets) > 10:
                        del snippets[:-10]
                snapshot = {
                    "preferences": dict(record["preferences"]),
                    "snippet_count": len(record["snippets"]),
                }

            duration_ms = (time.monotonic() - start_time) * 1000.0
            log_structured_event(
                "memory_consolidation_completed",
                span=span,
                agent_name=agent_name,
                session_id=session_id,
                extracted_keys=sorted(extracted.keys()),
                snippet_count=snapshot["snippet_count"],
                duration_ms=round(duration_ms, 2),
            )
            _finish_span(span, status="ok", duration_ms=duration_ms)
            return snapshot
        except Exception as exc:  # pragma: no cover - defensive background guard
            duration_ms = (time.monotonic() - start_time) * 1000.0
            log_structured_event(
                "memory_consolidation_failed",
                severity="ERROR",
                span=span,
                agent_name=agent_name,
                session_id=session_id,
                error=str(exc),
                duration_ms=round(duration_ms, 2),
            )
            _finish_span(
                span,
                status="error",
                duration_ms=duration_ms,
                error_code="memory_consolidation_error",
            )
            return {"preferences": {}, "snippet_count": 0}

    async def _consolidate_async(
        self,
        session_id: str,
        agent_name: str,
        raw_text: str,
        memory_service: Any | None = None,
        session_obj: Any | None = None,
    ) -> dict[str, Any]:
        """Run consolidation asynchronously and optionally persist to ADK memory service."""
        result = await asyncio.to_thread(
            self._consolidate_sync,
            session_id,
            agent_name,
            raw_text,
        )
        if memory_service is not None and session_obj is not None:
            add_fn = getattr(memory_service, "add_session_to_memory", None)
            if callable(add_fn):
                try:
                    await add_fn(session_obj)
                    log_structured_event(
                        "memory_service_persisted",
                        agent_name=agent_name,
                        session_id=session_id,
                    )
                except Exception as exc:  # pragma: no cover - optional backend failure
                    log_structured_event(
                        "memory_service_persist_failed",
                        severity="WARNING",
                        agent_name=agent_name,
                        session_id=session_id,
                        error=str(exc),
                    )
        return result

    def schedule_consolidation(
        self,
        *,
        session_id: str,
        agent_name: str,
        text: str,
        memory_service: Any | None = None,
        session_obj: Any | None = None,
    ) -> str:
        """Queue background consolidation without blocking the agent response."""
        log_structured_event(
            "memory_consolidation_scheduled",
            agent_name=agent_name,
            session_id=session_id,
        )
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            thread = threading.Thread(
                target=self._consolidate_sync,
                args=(session_id, agent_name, text),
                daemon=True,
                name=f"memory-consolidate-{session_id[:8]}",
            )
            with self._lock:
                self._pending_threads = [t for t in self._pending_threads if t.is_alive()]
                self._pending_threads.append(thread)
            thread.start()
            return "background_thread"

        task = loop.create_task(
            self._consolidate_async(
                session_id=session_id,
                agent_name=agent_name,
                raw_text=text,
                memory_service=memory_service,
                session_obj=session_obj,
            )
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return "asyncio_task"

    def get_session_memory(self, session_id: str) -> dict[str, Any]:
        """Return a shallow copy of consolidated PII-redacted memory for a session."""
        with self._lock:
            entry = self._store.get(session_id)
            if entry is None:
                return {"preferences": {}, "snippets": []}
            return {
                "preferences": dict(entry["preferences"]),
                "snippets": list(entry["snippets"]),
            }

    async def flush_async_tasks(self) -> None:
        """Await pending asyncio tasks (used by tests and clean shutdowns)."""
        while self._pending_tasks:
            tasks = list(self._pending_tasks)
            await asyncio.gather(*tasks, return_exceptions=True)

    def flush_threads(self, timeout: float = 2.0) -> None:
        """Join pending daemon threads (used by tests)."""
        with self._lock:
            threads = list(self._pending_threads)
        for thread in threads:
            thread.join(timeout=timeout)


memory_manager = AsyncMemoryManager()


def _extract_recent_user_text(callback_context: Any) -> str:
    """Safely gather the latest user turn text from an ADK CallbackContext."""
    user_content = getattr(callback_context, "user_content", None)
    if user_content is not None:
        parts = getattr(user_content, "parts", None) or []
        joined = " ".join(
            text for part in parts if isinstance((text := getattr(part, "text", None)), str)
        ).strip()
        if joined:
            return joined

    session = getattr(callback_context, "session", None)
    events = getattr(session, "events", None) or []
    for event in reversed(events):
        content = getattr(event, "content", None)
        if getattr(content, "role", None) == "user":
            parts = getattr(content, "parts", None) or []
            joined = " ".join(
                text for part in parts if isinstance((text := getattr(part, "text", None)), str)
            ).strip()
            if joined:
                return joined
    return ""


def schedule_async_memory_after_agent_callback(callback_context: Any) -> None:
    """ADK ``after_agent_callback`` scheduling non-blocking memory consolidation.

    Returns ``None`` immediately so response latency is unaffected while
    durable runner preferences are scrubbed and consolidated in the background.

    Args:
        callback_context: ADK CallbackContext (required exact parameter name).

    Returns:
        ``None`` (does not append extra user-facing messages).
    """
    agent_name = str(getattr(callback_context, "agent_name", "unknown"))
    session = getattr(callback_context, "session", None)
    session_id = getattr(session, "id", None) if session is not None else None
    if session_id is None:
        session_id = str(getattr(callback_context, "session_id", "local-session"))

    text = _extract_recent_user_text(callback_context)
    if not text:
        return None

    inv_ctx = getattr(callback_context, "_invocation_context", None)
    memory_service = getattr(inv_ctx, "memory_service", None) if inv_ctx is not None else None

    memory_manager.schedule_consolidation(
        session_id=str(session_id),
        agent_name=agent_name,
        text=text,
        memory_service=memory_service,
        session_obj=session,
    )
    return None
