"""Deterministic tools for the Trail Stride Concierge agent (Slice 1).

All tools validate inputs and outputs with Pydantic models from ``app.schemas``
and return structured ``ToolErrorResponse`` dictionaries instead of raising
exceptions so the LLM can explain problems and self-correct.
"""

from __future__ import annotations

import json
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.schemas import (
    DistanceTier,
    PrepRaceSummary,
    ProgressionIssue,
    ProgressionValidationReport,
    RaceCatalog,
    RaceSearchInput,
    RaceSearchResponse,
    RaceSpacingPair,
    RaceSpacingReport,
    ToolErrorResponse,
    TrailRace,
)

CATALOG_PATH = Path(__file__).resolve().parent / "data" / "synthetic_races.json"

# Recovery-only minimum days after completing a race of the given tier.
MIN_RECOVERY_DAYS_BY_TIER: dict[DistanceTier, int] = {
    "short": 5,
    "sub_ultra": 10,
    "ultra_50k": 21,
    "ultra_50m": 35,
    "ultra_100k": 49,
}

# Additional rebuild/taper buffer days recommended when preparing for the next tier.
REBUILD_BUFFER_DAYS_BY_TIER: dict[DistanceTier, int] = {
    "short": 2,
    "sub_ultra": 7,
    "ultra_50k": 14,
    "ultra_50m": 21,
    "ultra_100k": 28,
}

# Minimum lead days between a shorter tune-up/test race and the goal race.
MIN_TEST_RACE_LEAD_DAYS_BY_TIER: dict[DistanceTier, int] = {
    "short": 14,
    "sub_ultra": 21,
    "ultra_50k": 28,
    "ultra_50m": 35,
    "ultra_100k": 42,
}

MAX_TEST_RACE_LEAD_DAYS = 120
MIN_STEP_UP_RATIO = 0.45
PREFERRED_ULTRA_STEP_UP_RATIO = 0.60


@lru_cache(maxsize=1)
def _load_catalog() -> RaceCatalog:
    """Load and validate the synthetic trail-race catalog once per process."""
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return RaceCatalog.model_validate(raw)


def _error(error_code: str, message: str, recovery_hint: str) -> dict[str, Any]:
    """Serialize a structured error payload for the LLM."""
    return ToolErrorResponse(
        error_code=error_code,
        message=message,
        recovery_hint=recovery_hint,
    ).model_dump(mode="json")


def _catalog_facets(races: list[TrailRace]) -> tuple[list[str], list[str], list[str]]:
    """Return sorted distinct states, regions, and distance labels in the catalog."""
    states = sorted({race.state for race in races})
    regions = sorted({race.region for race in races})
    distances = [
        label
        for label, _ in sorted(
            {(race.distance_label, race.distance_miles) for race in races},
            key=lambda item: item[1],
        )
    ]
    return states, regions, distances


def _resolve_races(
    race_ids: list[str],
) -> tuple[list[TrailRace] | None, dict[str, Any] | None]:
    """Look up unique race IDs in the catalog, returning a guided error if invalid."""
    if not race_ids:
        return None, _error(
            error_code="missing_race_ids",
            message="No race_ids were provided.",
            recovery_hint=(
                "Call search_trail_races_by_region first to fetch valid race_id values."
            ),
        )

    cleaned_ids = [rid.strip() for rid in race_ids if isinstance(rid, str) and rid.strip()]
    if len(cleaned_ids) != len(race_ids):
        return None, _error(
            error_code="invalid_race_id_entry",
            message="One or more entries in race_ids were blank or non-text.",
            recovery_hint="Pass non-empty race_id strings from search_trail_races_by_region.",
        )

    seen: set[str] = set()
    duplicates: list[str] = []
    for rid in cleaned_ids:
        if rid in seen and rid not in duplicates:
            duplicates.append(rid)
        seen.add(rid)
    if duplicates:
        return None, _error(
            error_code="duplicate_race_id",
            message=f"Duplicate race_id values provided: {', '.join(duplicates)}.",
            recovery_hint="Provide each race_id only once when checking spacing or progression.",
        )

    catalog = _load_catalog()
    by_id = {race.race_id: race for race in catalog.races}
    unknown = [rid for rid in cleaned_ids if rid not in by_id]
    if unknown:
        valid_ids = ", ".join(sorted(by_id))
        return None, _error(
            error_code="unknown_race_id",
            message=f"Unknown race_id value(s): {', '.join(unknown)}.",
            recovery_hint=(
                "Use exact race_id values returned by search_trail_races_by_region. "
                f"Valid catalog IDs: {valid_ids}."
            ),
        )

    return [by_id[rid] for rid in cleaned_ids], None


def search_trail_races_by_region(
    state: str | None = None,
    region: str | None = None,
    distance_label: str | None = None,
    min_distance_miles: float | None = None,
    max_distance_miles: float | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    season: str | None = None,
) -> dict[str, Any]:
    """Search the synthetic multi-state trail-race catalog using optional filters.

    Use this tool before naming or recommending any specific race, date, cutoff,
    or elevation profile. Distances use hybrid trail-race labels (for example
    ``10K``, ``Half``, ``25K``, ``50K``, ``50M``, ``100K``) paired with
    ``distance_miles``; elevation is in feet and temperatures are in degrees
    Fahrenheit.

    Args:
        state: Optional two-letter US state postal code (for example ``"CO"``
            or ``"VT"``). Case-insensitive.
        region: Optional US region filter. Allowed values: ``"northeast"``,
            ``"southeast"``, ``"rockies"``, ``"southwest"``, ``"west"``.
        distance_label: Optional race distance label such as ``"10K"``,
            ``"Half"``, ``"25K"``, ``"50K"``, ``"50M"``, or ``"100K"``.
            Case-insensitive.
        min_distance_miles: Optional inclusive lower bound on race distance in
            miles (must be >= 0).
        max_distance_miles: Optional inclusive upper bound on race distance in
            miles (must be > 0 and >= ``min_distance_miles``).
        start_date: Optional inclusive earliest race date in ``YYYY-MM-DD``
            format.
        end_date: Optional inclusive latest race date in ``YYYY-MM-DD`` format.
        season: Optional climate season filter. Allowed values: ``"spring"``,
            ``"summer"``, ``"fall"``, ``"winter"``.

    Returns:
        A JSON-serializable dictionary matching ``RaceSearchResponse`` (with
        ``status`` of ``"ok"`` or ``"no_matches"`` and available catalog facets)
        or ``ToolErrorResponse`` when any filter value is invalid.
    """
    raw_filters: dict[str, Any] = {
        "state": state.strip().upper() if isinstance(state, str) and state.strip() else None,
        "region": region.strip().lower() if isinstance(region, str) and region.strip() else None,
        "distance_label": (
            distance_label.strip()
            if isinstance(distance_label, str) and distance_label.strip()
            else None
        ),
        "min_distance_miles": min_distance_miles,
        "max_distance_miles": max_distance_miles,
        "start_date": start_date.strip() if isinstance(start_date, str) and start_date.strip() else None,
        "end_date": end_date.strip() if isinstance(end_date, str) and end_date.strip() else None,
        "season": season.strip().lower() if isinstance(season, str) and season.strip() else None,
    }

    if raw_filters["state"] is not None and (
        len(raw_filters["state"]) != 2 or not raw_filters["state"].isalpha()
    ):
        return _error(
            error_code="invalid_state_code",
            message=f"'{state}' is not a valid two-letter US state postal code.",
            recovery_hint=(
                "Pass a two-letter postal code such as 'NC', 'VT', 'UT', 'AZ', "
                "'CO', 'CA', 'OR', or 'WA', or omit state to filter by region."
            ),
        )

    try:
        parsed = RaceSearchInput.model_validate(raw_filters)
    except ValidationError as exc:
        first_issue = exc.errors()[0]
        field = ".".join(str(part) for part in first_issue["loc"]) or "filters"
        return _error(
            error_code="invalid_search_filter",
            message=f"Invalid value for '{field}': {first_issue['msg']}.",
            recovery_hint=(
                "Use ISO dates (YYYY-MM-DD), non-negative mile bounds with "
                "min_distance_miles <= max_distance_miles, valid region "
                "(northeast/southeast/rockies/southwest/west), and valid season "
                "(spring/summer/fall/winter)."
            ),
        )

    catalog = _load_catalog()
    available_states, available_regions, available_distances = _catalog_facets(
        catalog.races
    )

    matches: list[TrailRace] = []
    for race in catalog.races:
        if parsed.state and race.state != parsed.state:
            continue
        if parsed.region and race.region != parsed.region:
            continue
        if (
            parsed.distance_label
            and race.distance_label.lower() != parsed.distance_label.lower()
        ):
            continue
        if (
            parsed.min_distance_miles is not None
            and race.distance_miles < parsed.min_distance_miles
        ):
            continue
        if (
            parsed.max_distance_miles is not None
            and race.distance_miles > parsed.max_distance_miles
        ):
            continue
        if parsed.start_date and race.race_date < parsed.start_date:
            continue
        if parsed.end_date and race.race_date > parsed.end_date:
            continue
        if parsed.season and race.season != parsed.season:
            continue
        matches.append(race)

    matches.sort(key=lambda race: (race.race_date, race.distance_miles))

    applied_filters: dict[str, str | float] = {}
    for key, value in parsed.model_dump(mode="json").items():
        if value is not None:
            applied_filters[key] = value

    if not matches:
        return RaceSearchResponse(
            status="no_matches",
            applied_filters=applied_filters,
            match_count=0,
            races=[],
            available_states=available_states,
            available_regions=available_regions,
            available_distances=available_distances,
            message="No synthetic trail races matched the requested filters.",
            recovery_hint=(
                "Try loosening one filter (for example broaden date range, switch "
                f"from state to region {available_regions}, or choose one of "
                f"{available_distances})."
            ),
        ).model_dump(mode="json")

    return RaceSearchResponse(
        status="ok",
        applied_filters=applied_filters,
        match_count=len(matches),
        races=matches,
        available_states=available_states,
        available_regions=available_regions,
        available_distances=available_distances,
        message=(
            f"Found {len(matches)} synthetic trail race(s). "
            "All entries are fictional assessment data."
        ),
    ).model_dump(mode="json")


def evaluate_race_spacing(race_ids: list[str]) -> dict[str, Any]:
    """Evaluate recovery and rebuild windows between two or more scheduled races.

    Races are sorted chronologically before comparing each consecutive pair. The
    tool checks whether ``days_between`` meets the minimum recovery days for the
    earlier race and the recommended gap including rebuild time for the next race.

    Args:
        race_ids: List of at least two distinct ``race_id`` strings returned by
            ``search_trail_races_by_region``. Order does not matter; the tool
            sorts by race date and flags if the input was reordered.

    Returns:
        A JSON-serializable dictionary matching ``RaceSpacingReport`` with
        pair-by-pair assessments (``insufficient_recovery``, ``tight_rebuild``,
        or ``adequate``), or ``ToolErrorResponse`` if fewer than two unique
        valid race IDs are supplied.
    """
    races, error = _resolve_races(race_ids)
    if error is not None or races is None:
        return error or _error(
            error_code="unknown_error",
            message="Unable to resolve race IDs.",
            recovery_hint="Verify race_ids using search_trail_races_by_region.",
        )

    if len(races) < 2:
        return _error(
            error_code="insufficient_races",
            message="At least two distinct race_id values are required to evaluate spacing.",
            recovery_hint=(
                "Call search_trail_races_by_region to pick a second race, then pass "
                "both race_id values to evaluate_race_spacing."
            ),
        )

    ordered = sorted(races, key=lambda race: (race.race_date, race.distance_miles))
    input_was_reordered = [race.race_id for race in races] != [
        race.race_id for race in ordered
    ]

    pairs: list[RaceSpacingPair] = []
    has_issue = False
    for first, second in zip(ordered[:-1], ordered[1:], strict=True):
        days_between = (second.race_date - first.race_date).days
        min_recovery = MIN_RECOVERY_DAYS_BY_TIER[first.distance_tier]
        rebuild_buffer = REBUILD_BUFFER_DAYS_BY_TIER[second.distance_tier]
        recommended_gap = min_recovery + rebuild_buffer

        if days_between == 0:
            has_issue = True
            assessment = "insufficient_recovery"
            guidance = (
                f"{first.name} and {second.name} fall on the same date "
                f"({first.race_date.isoformat()}). One must be replaced or dropped."
            )
        elif days_between < min_recovery:
            has_issue = True
            assessment = "insufficient_recovery"
            guidance = (
                f"Only {days_between} days between {first.distance_label} and "
                f"{second.distance_label}; minimum recovery after "
                f"{first.distance_label} is {min_recovery} days "
                f"(recommended gap with rebuild: {recommended_gap} days)."
            )
        elif days_between < recommended_gap:
            has_issue = True
            assessment = "tight_rebuild"
            guidance = (
                f"{days_between} days covers basic recovery ({min_recovery} days) "
                f"after {first.distance_label}, but leaves limited time to rebuild "
                f"and taper for {second.distance_label} (recommended: "
                f"{recommended_gap} days)."
            )
        else:
            assessment = "adequate"
            guidance = (
                f"{days_between} days meets both minimum recovery ({min_recovery} "
                f"days) and recommended rebuild gap ({recommended_gap} days)."
            )

        pairs.append(
            RaceSpacingPair(
                first_race_id=first.race_id,
                first_race_name=first.name,
                first_race_date=first.race_date,
                first_distance_label=first.distance_label,
                second_race_id=second.race_id,
                second_race_name=second.name,
                second_race_date=second.race_date,
                second_distance_label=second.distance_label,
                days_between=days_between,
                min_recovery_days=min_recovery,
                recommended_gap_days=recommended_gap,
                assessment=assessment,
                guidance=guidance,
            )
        )

    status = "needs_adjustment" if has_issue else "adequate"
    overall_summary = (
        "All consecutive races meet recommended recovery and rebuild windows."
        if status == "adequate"
        else (
            "One or more consecutive race pairs are scheduled closer together "
            "than recommended recovery or rebuild guidelines."
        )
    )
    recovery_hint = (
        None
        if status == "adequate"
        else (
            "Use search_trail_races_by_region with shifted start_date/end_date "
            "bounds to swap a cramped race for one further out."
        )
    )

    return RaceSpacingReport(
        status=status,
        input_was_reordered=input_was_reordered,
        ordered_race_ids=[race.race_id for race in ordered],
        pairs=pairs,
        overall_summary=overall_summary,
        recovery_hint=recovery_hint,
    ).model_dump(mode="json")


def validate_race_progression_ladder(
    race_ids: list[str],
    goal_race_id: str | None = None,
    current_longest_completed_miles: float = 0.0,
) -> dict[str, Any]:
    """Validate whether a multi-race schedule progresses safely to a goal race.

    Checks progressive distance build rules and shorter "test/tune-up" race
    placement before the goal ("A") race. These are general planning rules of
    thumb, not personalized medical advice.

    Args:
        race_ids: One or more distinct ``race_id`` strings in the runner's
            planned schedule (from ``search_trail_races_by_region``).
        goal_race_id: Optional ``race_id`` identifying the primary goal ("A")
            race. Must appear in ``race_ids`` when supplied. If omitted, the
            longest-distance race in ``race_ids`` is treated as the goal race.
        current_longest_completed_miles: Longest trail race or continuous run
            distance (in miles) the runner has recently completed (must be >= 0).
            Defaults to ``0.0`` when unknown.

    Returns:
        A JSON-serializable dictionary matching ``ProgressionValidationReport``
        with blocker/warning issues and concrete search hints, or
        ``ToolErrorResponse`` when inputs are invalid.
    """
    if current_longest_completed_miles < 0:
        return _error(
            error_code="invalid_completed_distance",
            message="current_longest_completed_miles cannot be negative.",
            recovery_hint="Pass 0.0 if unknown, or a positive distance in miles.",
        )

    races, error = _resolve_races(race_ids)
    if error is not None or races is None:
        return error or _error(
            error_code="unknown_error",
            message="Unable to resolve race IDs.",
            recovery_hint="Verify race_ids using search_trail_races_by_region.",
        )

    ordered = sorted(races, key=lambda race: (race.race_date, race.distance_miles))

    if goal_race_id is not None:
        target_id = goal_race_id.strip()
        goal_race = next((race for race in ordered if race.race_id == target_id), None)
        if goal_race is None:
            return _error(
                error_code="goal_race_not_in_schedule",
                message=f"goal_race_id '{goal_race_id}' is not included in race_ids.",
                recovery_hint=(
                    "Include goal_race_id inside race_ids or omit goal_race_id to "
                    "auto-select the longest race in the schedule."
                ),
            )
    else:
        goal_race = max(ordered, key=lambda race: (race.distance_miles, race.race_date))

    issues: list[ProgressionIssue] = []
    prep_races = [
        race
        for race in ordered
        if race.race_id != goal_race.race_id and race.race_date <= goal_race.race_date
    ]

    prep_summaries = [
        PrepRaceSummary(
            race_id=race.race_id,
            name=race.name,
            race_date=race.race_date,
            distance_label=race.distance_label,
            distance_miles=race.distance_miles,
            days_before_goal=(goal_race.race_date - race.race_date).days,
        )
        for race in prep_races
    ]

    for race in prep_races:
        days_before = (goal_race.race_date - race.race_date).days
        if days_before == 0:
            issues.append(
                ProgressionIssue(
                    severity="blocker",
                    code="same_day_conflict",
                    message=(
                        f"{race.name} is on the same date as goal race "
                        f"{goal_race.name} ({goal_race.race_date.isoformat()})."
                    ),
                    recovery_hint="Remove or replace one of the conflicting races.",
                )
            )
            continue

        if race.distance_miles > goal_race.distance_miles:
            issues.append(
                ProgressionIssue(
                    severity="warning",
                    code="longer_race_before_goal",
                    message=(
                        f"{race.name} ({race.distance_label}, {race.distance_miles} mi) "
                        f"is longer than goal race {goal_race.name} "
                        f"({goal_race.distance_label}, {goal_race.distance_miles} mi) "
                        f"and occurs {days_before} days earlier."
                    ),
                    recovery_hint=(
                        "Confirm whether the longer race should be marked as "
                        "goal_race_id, or move the shorter race earlier as a test race."
                    ),
                )
            )

        min_lead = MIN_TEST_RACE_LEAD_DAYS_BY_TIER[race.distance_tier]
        if days_before < min_lead:
            issues.append(
                ProgressionIssue(
                    severity="blocker",
                    code="prep_race_too_close",
                    message=(
                        f"Prep race {race.name} ({race.distance_label}) is only "
                        f"{days_before} days before {goal_race.name}; recommended "
                        f"minimum lead time is {min_lead} days to recover and taper."
                    ),
                    recovery_hint=(
                        f"Look for a {race.distance_label} or shorter race at least "
                        f"{min_lead} days before {goal_race.race_date.isoformat()}."
                    ),
                )
            )
        elif days_before > MAX_TEST_RACE_LEAD_DAYS:
            issues.append(
                ProgressionIssue(
                    severity="warning",
                    code="prep_race_too_early",
                    message=(
                        f"Prep race {race.name} ({race.distance_label}) is "
                        f"{days_before} days before {goal_race.name}, which is outside "
                        f"the typical {MAX_TEST_RACE_LEAD_DAYS}-day tune-up window."
                    ),
                    recovery_hint=(
                        "Consider adding a closer tune-up race to rehearse pacing, "
                        "nutrition, and gear closer to goal race day."
                    ),
                )
            )

    shorter_prep_miles = [
        race.distance_miles
        for race in prep_races
        if race.distance_miles < goal_race.distance_miles
        and race.race_date < goal_race.race_date
    ]
    longest_prior_prep = max(shorter_prep_miles, default=0.0)
    effective_prior_miles = max(current_longest_completed_miles, longest_prior_prep)

    min_bridge_miles = round(goal_race.distance_miles * MIN_STEP_UP_RATIO, 1)
    preferred_bridge_miles = round(
        goal_race.distance_miles * PREFERRED_ULTRA_STEP_UP_RATIO, 1
    )

    if goal_race.distance_miles > 15.5 and effective_prior_miles < min_bridge_miles:
        window_start = (
            goal_race.race_date - timedelta(days=MAX_TEST_RACE_LEAD_DAYS)
        ).isoformat()
        window_end = (goal_race.race_date - timedelta(days=28)).isoformat()
        prior_desc = (
            "no prior longest distance provided"
            if current_longest_completed_miles == 0.0
            else f"{current_longest_completed_miles} mi completed"
        )
        issues.append(
            ProgressionIssue(
                severity="blocker",
                code="missing_stepping_stone_race",
                message=(
                    f"Goal race {goal_race.name} ({goal_race.distance_label}, "
                    f"{goal_race.distance_miles} mi) needs a shorter stepping-stone "
                    f"or test race of at least {min_bridge_miles} mi beforehand "
                    f"({prior_desc}; longest planned prep race: {longest_prior_prep} mi)."
                ),
                recovery_hint=(
                    "Call search_trail_races_by_region with "
                    f"min_distance_miles={min_bridge_miles}, "
                    f"max_distance_miles={round(goal_race.distance_miles - 0.1, 1)}, "
                    f"start_date='{window_start}', end_date='{window_end}'."
                ),
            )
        )
    elif (
        goal_race.distance_tier in {"ultra_50m", "ultra_100k"}
        and effective_prior_miles < preferred_bridge_miles
    ):
        issues.append(
            ProgressionIssue(
                severity="warning",
                code="consider_closer_distance_bridge",
                message=(
                    f"Moving up to {goal_race.name} ({goal_race.distance_label}, "
                    f"{goal_race.distance_miles} mi) from {effective_prior_miles} mi "
                    f"meets the minimum bridge ({min_bridge_miles} mi), but a race "
                    f"near {preferred_bridge_miles} mi would give stronger pacing and "
                    "fueling rehearsal."
                ),
                recovery_hint=(
                    "Optionally search for an intermediate race closer to "
                    f"{preferred_bridge_miles} mi at least 35 days before "
                    f"{goal_race.race_date.isoformat()}."
                ),
            )
        )

    has_blocker = any(issue.severity == "blocker" for issue in issues)
    status = "needs_adjustment" if (has_blocker or issues) else "valid"

    if not issues:
        summary = (
            f"Progression toward {goal_race.name} ({goal_race.distance_label}) "
            "looks well-structured with no timing or step-up flags."
        )
    elif has_blocker:
        summary = (
            f"Progression toward {goal_race.name} ({goal_race.distance_label}) "
            f"has {sum(i.severity == 'blocker' for i in issues)} blocker(s) and "
            f"{sum(i.severity == 'warning' for i in issues)} warning(s) to resolve."
        )
    else:
        summary = (
            f"Progression toward {goal_race.name} ({goal_race.distance_label}) "
            "has no hard blockers, with optional warning(s) to review."
        )

    return ProgressionValidationReport(
        status=status,
        goal_race_id=goal_race.race_id,
        goal_race_name=goal_race.name,
        goal_distance_label=goal_race.distance_label,
        goal_distance_miles=goal_race.distance_miles,
        current_longest_completed_miles=current_longest_completed_miles,
        ordered_race_ids=[race.race_id for race in ordered],
        prep_races_before_goal=prep_summaries,
        issues=issues,
        summary=summary,
    ).model_dump(mode="json")
