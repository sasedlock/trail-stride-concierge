"""Deterministic tools for the Trail Stride Concierge agent (Slice 1).

All tools validate inputs and outputs with Pydantic models from ``app.schemas``
and return structured ``ToolErrorResponse`` dictionaries instead of raising
exceptions so the LLM can explain problems and self-correct.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.schemas import (
    DistanceTier,
    GearChecklistItem,
    LogisticsCatalog,
    PrepRaceSummary,
    ProgressionIssue,
    ProgressionValidationReport,
    RaceCatalog,
    RaceFuelingPlan,
    RaceGearChecklist,
    RaceSearchInput,
    RaceSearchResponse,
    RaceSpacingPair,
    RaceSpacingReport,
    RaceTravelAndLodgingPlan,
    ScheduleLockResult,
    SweatProfile,
    ToolErrorResponse,
    TrailRace,
    TrainingBlockPlan,
    TrainingBlockWeek,
    TrainingPhase,
)

CATALOG_PATH = Path(__file__).resolve().parent / "data" / "synthetic_races.json"
LOGISTICS_PATH = Path(__file__).resolve().parent / "data" / "synthetic_logistics.json"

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


@lru_cache(maxsize=1)
def _load_logistics() -> LogisticsCatalog:
    """Load and validate synthetic travel/lodging data once per process."""
    raw = json.loads(LOGISTICS_PATH.read_text(encoding="utf-8"))
    return LogisticsCatalog.model_validate(raw)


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


RECOMMENDED_MIN_WEEKS_BY_TIER: dict[DistanceTier, int] = {
    "short": 6,
    "sub_ultra": 8,
    "ultra_50k": 12,
    "ultra_50m": 16,
    "ultra_100k": 20,
}

TAPER_WEEKS_BY_TIER: dict[DistanceTier, int] = {
    "short": 1,
    "sub_ultra": 1,
    "ultra_50k": 2,
    "ultra_50m": 2,
    "ultra_100k": 3,
}

TARGET_PEAK_WEEKLY_MILES_BY_TIER: dict[DistanceTier, float] = {
    "short": 20.0,
    "sub_ultra": 30.0,
    "ultra_50k": 42.0,
    "ultra_50m": 55.0,
    "ultra_100k": 65.0,
}

LONG_RUN_CAP_MILES_BY_TIER: dict[DistanceTier, float] = {
    "short": 8.0,
    "sub_ultra": 14.0,
    "ultra_50k": 22.0,
    "ultra_50m": 28.0,
    "ultra_100k": 32.0,
}

MANDATORY_TAG_LABELS: dict[str, tuple[str, str]] = {
    "wind_shell": ("Packable wind shell", "Required/listed for exposed wind or ridge transitions."),
    "rain_shell": ("Seam-sealed rain shell", "Required for variable mountain or spring rain."),
    "waterproof_shell": ("Waterproof hooded shell", "Required for sustained wet conditions."),
    "light_rain_jacket": ("Lightweight rain jacket", "Recommended/listed for passing showers."),
    "light_shell": ("Lightweight packable shell", "Listed for alpine temperature swings."),
    "warm_midlayer": ("Thermal midlayer (grid fleece or light puffy)", "Listed for cold high-elevation sections."),
    "long_sleeve_base": ("Moisture-wicking long-sleeve shirt", "Listed for cool fall race start."),
    "insulated_long_sleeve": ("Insulated thermal long-sleeve top", "Listed for winter temperatures."),
    "gloves": ("Lightweight trail gloves", "Listed for cold starts or exposed passes."),
    "beanie": ("Warm beanie or earband", "Listed for heat retention in cold weather."),
    "light_hydration": ("Handheld flask or small hydration belt (16-20 oz)", "Listed baseline hydration."),
    "hydration_vest": ("Hydration vest (32+ oz capacity)", "Listed for aid-station spacing."),
    "hydration_vest_1_5l": ("Hydration vest (50 oz / 1.5L capacity)", "Listed for longer warm/remote stretches."),
    "hydration_vest_2l": ("Hydration vest (68 oz / 2L capacity)", "Listed for long alpine segments."),
    "reusable_cup": ("Collapsible reusable cup", "Listed for cupless aid stations."),
    "sun_protection": ("Broad-spectrum sunscreen and UV sunglasses", "Listed for exposed terrain."),
    "sun_hat": ("Wide-brim or legionnaire sun hat", "Listed for low-shade canyon exposure."),
    "electrolytes": ("Electrolyte capsules or drink mix", "Listed for salt replacement in warm conditions."),
    "ice_bandana": ("Ice bandana or cooling neck wrap", "Listed for summer/hot canyon cooling at aid stations."),
    "whistle": ("Emergency whistle", "Listed safety signaling item."),
    "headlamp_plus_backup": ("Headlamp plus backup light/batteries", "Listed for pre-dawn start or night finish."),
    "emergency_bivvy": ("Emergency foil bivvy/blanket", "Listed cold/alpine overnight safety item."),
    "microspikes_recommended": ("Microspikes or traction cleats", "Listed for compact snow or icy switchbacks."),
}


def _haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute approximate great-circle distance in miles between two coordinates."""
    earth_radius_miles = 3958.8
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return 2 * earth_radius_miles * math.asin(math.sqrt(a))


def calculate_training_block_schedule(
    race_id: str,
    start_date: str,
    current_weekly_miles: float,
) -> dict[str, Any]:
    """Generate a deterministic week-by-week training, taper, and recovery plan.

    Computes available weeks until race day, applies a conservative ~10% weekly
    ramp with cutback weeks every 4th build week, inserts distance-appropriate
    taper weeks before race week, and reports post-race recovery days.

    Args:
        race_id: Valid ``race_id`` from ``search_trail_races_by_region``.
        start_date: Planned training start date in ``YYYY-MM-DD`` format (must
            be strictly before the race date).
        current_weekly_miles: Runner's current sustainable weekly volume in
            miles (must be > 0).

    Returns:
        A JSON-serializable dictionary matching ``TrainingBlockPlan`` or
        ``ToolErrorResponse`` when inputs are invalid.
    """
    races, error = _resolve_races([race_id])
    if error is not None or races is None:
        return error or _error(
            error_code="unknown_error",
            message="Unable to resolve race_id.",
            recovery_hint="Verify race_id using search_trail_races_by_region.",
        )
    race = races[0]

    try:
        start_dt = date.fromisoformat(start_date.strip())
    except (AttributeError, ValueError):
        return _error(
            error_code="invalid_start_date",
            message=f"'{start_date}' is not a valid YYYY-MM-DD date.",
            recovery_hint="Pass start_date in ISO format, for example '2027-01-04'.",
        )

    if current_weekly_miles <= 0:
        return _error(
            error_code="invalid_weekly_miles",
            message="current_weekly_miles must be greater than 0.",
            recovery_hint="Pass a positive baseline such as 15.0 or 25.0 miles/week.",
        )

    days_until_race = (race.race_date - start_dt).days
    if days_until_race <= 0:
        return _error(
            error_code="start_date_not_before_race",
            message=(
                f"start_date ({start_dt.isoformat()}) must be before "
                f"{race.name} ({race.race_date.isoformat()})."
            ),
            recovery_hint="Pick an earlier start_date or select a later race.",
        )

    total_weeks = max(1, days_until_race // 7)
    min_recommended = RECOMMENDED_MIN_WEEKS_BY_TIER[race.distance_tier]
    taper_weeks = TAPER_WEEKS_BY_TIER[race.distance_tier]
    if total_weeks <= taper_weeks:
        taper_weeks = max(1, total_weeks - 1) if total_weeks > 1 else 1
    target_peak = max(
        current_weekly_miles,
        TARGET_PEAK_WEEKLY_MILES_BY_TIER[race.distance_tier],
    )
    long_run_cap = LONG_RUN_CAP_MILES_BY_TIER[race.distance_tier]
    recovery_days = MIN_RECOVERY_DAYS_BY_TIER[race.distance_tier]

    warnings: list[str] = []
    status = "ok"
    if total_weeks < min_recommended:
        status = "compressed_timeline"
        warnings.append(
            f"Only {total_weeks} week(s) until {race.name}; recommended minimum "
            f"for {race.distance_label} is {min_recommended} weeks."
        )

    build_week_count = max(0, total_weeks - taper_weeks)
    weekly_miles = float(current_weekly_miles)
    weeks: list[TrainingBlockWeek] = []
    peak_miles = float(current_weekly_miles)
    peak_long = round(min(weekly_miles * 0.35, long_run_cap), 1)

    for idx in range(build_week_count):
        week_num = idx + 1
        week_start = start_dt + timedelta(days=idx * 7)
        if idx == build_week_count - 1 and build_week_count >= 2:
            phase: TrainingPhase = "peak"
            weekly_miles = min(target_peak, round(weekly_miles * 1.08, 1))
            focus = "Peak endurance week with race-specific terrain and fueling rehearsal."
        elif week_num % 4 == 0:
            phase = "cutback"
            weekly_miles = max(current_weekly_miles * 0.85, round(weekly_miles * 0.80, 1))
            focus = "Recovery/cutback week to absorb training load."
        elif idx == 0:
            phase = "base"
            weekly_miles = round(current_weekly_miles, 1)
            focus = "Establish consistent aerobic trail mileage."
        else:
            phase = "build"
            weekly_miles = min(target_peak, round(weekly_miles * 1.10, 1))
            focus = "Progressive build (~10% cap); include vertical climb matching course."

        long_run = round(min(max(weekly_miles * 0.35, 3.0), long_run_cap), 1)
        peak_miles = max(peak_miles, weekly_miles)
        peak_long = max(peak_long, long_run)
        weeks.append(
            TrainingBlockWeek(
                week_number=week_num,
                week_start_date=week_start,
                phase=phase,
                target_weekly_miles=round(weekly_miles, 1),
                long_run_miles=long_run,
                focus=focus,
            )
        )

    if status == "compressed_timeline" and peak_miles < target_peak * 0.8:
        warnings.append(
            f"Safe progression caps peak volume near {peak_miles:.1f} mi/week "
            f"(below typical {target_peak:.1f} mi/week target for {race.distance_label})."
        )

    for taper_idx in range(taper_weeks):
        week_num = build_week_count + taper_idx + 1
        week_start = start_dt + timedelta(days=(week_num - 1) * 7)
        is_race_week = taper_idx == taper_weeks - 1
        if is_race_week:
            phase = "race_week"
            taper_miles = max(6.0, round(peak_miles * 0.40, 1))
            long_run = round(min(race.distance_miles, max(2.0, taper_miles * 0.30)), 1)
            focus = (
                f"Race week for {race.name} ({race.race_date.isoformat()}): "
                "easy shakeouts, pack gear, prioritize sleep and carbs."
            )
        else:
            phase = "taper"
            factor = 0.72 if taper_weeks == 2 or taper_idx == 0 else 0.55
            taper_miles = max(8.0, round(peak_miles * factor, 1))
            long_run = round(min(long_run_cap * 0.6, max(4.0, taper_miles * 0.35)), 1)
            focus = "Reduce volume while keeping short strides and practiced gear."

        weeks.append(
            TrainingBlockWeek(
                week_number=week_num,
                week_start_date=week_start,
                phase=phase,
                target_weekly_miles=taper_miles,
                long_run_miles=long_run,
                focus=focus,
            )
        )

    return TrainingBlockPlan(
        status=status,
        race_id=race.race_id,
        race_name=race.name,
        race_date=race.race_date,
        distance_label=race.distance_label,
        start_date=start_dt,
        total_weeks=total_weeks,
        recommended_min_weeks=min_recommended,
        taper_weeks=taper_weeks,
        post_race_recovery_days=recovery_days,
        current_weekly_miles=round(float(current_weekly_miles), 1),
        peak_weekly_miles=round(peak_miles, 1),
        peak_long_run_miles=round(peak_long, 1),
        weeks=weeks,
        warnings=warnings,
        disclaimer=(
            "General training template only (synthetic assessment data)—adjust "
            "for fatigue, terrain, and stop/consult a professional for pain or injury."
        ),
    ).model_dump(mode="json")


def estimate_race_fueling_plan(
    race_id: str,
    estimated_hours: float | None = None,
    expected_high_f: int | None = None,
    sweat_profile: str = "moderate",
) -> dict[str, Any]:
    """Estimate hourly and total race fueling ranges in US hybrid units.

    Fluids are reported in ounces (``oz``), carbohydrates in grams (``g``), and
    sodium in milligrams (``mg``). Returns planning ranges rather than rigid
    prescriptions so runners can test tolerance during training and test races.

    Args:
        race_id: Valid ``race_id`` from ``search_trail_races_by_region``.
        estimated_hours: Optional expected finish time in hours (must be > 0).
            Defaults to a conservative estimate derived from distance, climb,
            and course cutoff.
        expected_high_f: Optional expected peak race-day temperature in degrees
            Fahrenheit. Defaults to the catalog's ``typical_high_f``.
        sweat_profile: General sweat loss tier: ``"light"``, ``"moderate"``, or
            ``"heavy"``.

    Returns:
        A JSON-serializable dictionary matching ``RaceFuelingPlan`` or
        ``ToolErrorResponse`` when inputs are invalid.
    """
    races, error = _resolve_races([race_id])
    if error is not None or races is None:
        return error or _error(
            error_code="unknown_error",
            message="Unable to resolve race_id.",
            recovery_hint="Verify race_id using search_trail_races_by_region.",
        )
    race = races[0]

    profile = sweat_profile.strip().lower() if isinstance(sweat_profile, str) else ""
    if profile not in {"light", "moderate", "heavy"}:
        return _error(
            error_code="invalid_sweat_profile",
            message=f"'{sweat_profile}' is not a valid sweat_profile.",
            recovery_hint="Use 'light', 'moderate', or 'heavy'.",
        )

    if estimated_hours is not None and estimated_hours <= 0:
        return _error(
            error_code="invalid_estimated_hours",
            message="estimated_hours must be greater than 0.",
            recovery_hint="Provide a positive finish-time estimate in hours, or omit it.",
        )

    if estimated_hours is None:
        base_hours = (race.distance_miles / 4.5) + (race.elevation_gain_ft / 3500.0)
        hours = round(min(race.cutoff_hours * 0.9, max(1.0, base_hours)), 1)
    else:
        hours = round(float(estimated_hours), 1)

    high_f = race.typical_high_f if expected_high_f is None else int(expected_high_f)

    if hours < 1.5:
        carb_low, carb_high = 30, 45
    elif hours < 3.0:
        carb_low, carb_high = 45, 60
    elif hours < 6.0:
        carb_low, carb_high = 60, 75
    else:
        carb_low, carb_high = 60, 90

    fluid_bands: dict[SweatProfile, tuple[int, int]] = {
        "light": (12, 16),
        "moderate": (16, 22),
        "heavy": (22, 28),
    }
    sodium_bands: dict[SweatProfile, tuple[int, int]] = {
        "light": (300, 500),
        "moderate": (500, 750),
        "heavy": (750, 1000),
    }

    typed_profile: SweatProfile = profile  # type: ignore[assignment]
    fluid_low, fluid_high = fluid_bands[typed_profile]
    sodium_low, sodium_high = sodium_bands[typed_profile]

    assumptions = [
        f"Duration based on {hours} hrs (course cutoff: {race.cutoff_hours} hrs).",
        f"High temperature modeled at {high_f}°F (sweat profile: {typed_profile}).",
    ]
    if high_f >= 80:
        fluid_low += 4
        fluid_high += 4
        assumptions.append("Heat adjustment (+4 oz/hr) applied for temps >= 80°F.")
    elif high_f >= 72:
        fluid_low += 2
        fluid_high += 2
        assumptions.append("Warm-weather adjustment (+2 oz/hr) applied for temps 72-79°F.")
    elif high_f <= 45:
        fluid_low = max(10, fluid_low - 2)
        fluid_high = max(14, fluid_high - 2)
        assumptions.append("Cool-weather adjustment (-2 oz/hr) applied for temps <= 45°F.")

    if high_f >= 75:
        sodium_low += 150
        sodium_high += 150
        assumptions.append("Warm-weather sodium bump (+150 mg/hr) applied for temps >= 75°F.")

    return RaceFuelingPlan(
        race_id=race.race_id,
        race_name=race.name,
        distance_label=race.distance_label,
        distance_miles=race.distance_miles,
        elevation_gain_ft=race.elevation_gain_ft,
        estimated_hours=hours,
        expected_high_f=high_f,
        sweat_profile=typed_profile,
        carbs_g_per_hour_range=f"{carb_low}-{carb_high} g/hr",
        total_carbs_g_range=f"{round(carb_low * hours)}-{round(carb_high * hours)} g",
        fluids_oz_per_hour_range=f"{fluid_low}-{fluid_high} oz/hr",
        total_fluids_oz_range=f"{round(fluid_low * hours)}-{round(fluid_high * hours)} oz",
        sodium_mg_per_hour_range=f"{sodium_low}-{sodium_high} mg/hr",
        total_sodium_mg_range=f"{round(sodium_low * hours)}-{round(sodium_high * hours)} mg",
        assumptions=assumptions,
        rehearsal_note=(
            "General endurance planning ranges—not medical advice. Practice this "
            "fueling mix during long runs and shorter test races, and avoid "
            "over-drinking plain water without electrolytes."
        ),
    ).model_dump(mode="json")


def search_race_travel_and_lodging(
    race_id: str,
    origin_state: str,
    max_drive_hours: float = 5.5,
    max_nightly_tier: str | None = None,
) -> dict[str, Any]:
    """Recommend drive-vs-fly travel, overnight stays, and synthetic lodging options.

    Uses approximate state-center coordinates (synthetic data) to estimate road
    miles and driving time without calling live external travel APIs.

    Args:
        race_id: Valid ``race_id`` from ``search_trail_races_by_region``.
        origin_state: Two-letter US state postal code where the runner starts
            (for example ``"GA"`` or ``"TX"``). Case-insensitive.
        max_drive_hours: Driving threshold in hours (must be > 0). Distances
            beyond this recommend flying to the race's nearest hub airport.
        max_nightly_tier: Optional lodging budget ceiling: ``"budget"``,
            ``"mid"``, or ``"upscale"``.

    Returns:
        A JSON-serializable dictionary matching ``RaceTravelAndLodgingPlan`` or
        ``ToolErrorResponse`` when inputs are invalid.
    """
    races, error = _resolve_races([race_id])
    if error is not None or races is None:
        return error or _error(
            error_code="unknown_error",
            message="Unable to resolve race_id.",
            recovery_hint="Verify race_id using search_trail_races_by_region.",
        )
    race = races[0]

    if max_drive_hours <= 0:
        return _error(
            error_code="invalid_max_drive_hours",
            message="max_drive_hours must be greater than 0.",
            recovery_hint="Pass a positive driving threshold such as 5.5 hours.",
        )

    logistics = _load_logistics()
    origin = origin_state.strip().upper() if isinstance(origin_state, str) else ""
    if origin not in logistics.state_centers:
        return _error(
            error_code="invalid_origin_state",
            message=f"'{origin_state}' is not a recognized two-letter US state code.",
            recovery_hint="Pass a two-letter US state code such as 'NC', 'TX', or 'WA'.",
        )

    tier_rank = {"budget": 1, "mid": 2, "upscale": 3}
    normalized_tier = (
        max_nightly_tier.strip().lower()
        if isinstance(max_nightly_tier, str) and max_nightly_tier.strip()
        else None
    )
    if normalized_tier is not None and normalized_tier not in tier_rank:
        return _error(
            error_code="invalid_lodging_tier",
            message=f"'{max_nightly_tier}' is not a valid lodging tier.",
            recovery_hint="Use 'budget', 'mid', 'upscale', or omit max_nightly_tier.",
        )

    o_lat, o_lon = logistics.state_centers[origin]
    r_lat, r_lon = logistics.state_centers[race.state]
    if origin == race.state:
        road_miles = 45
    else:
        straight_miles = _haversine_miles(o_lat, o_lon, r_lat, r_lon)
        road_miles = max(45, round(straight_miles * 1.22))

    drive_hours = round(road_miles / 55.0, 1)
    recommended_mode = "drive" if drive_hours <= max_drive_hours else "fly"

    fatigue_notes: list[str] = []
    if race.start_time_local <= "06:00":
        fatigue_notes.append(
            f"Early {race.start_time_local} start—stay close to the start line the night before."
        )
    if recommended_mode == "fly":
        fatigue_notes.append(
            f"Estimated {drive_hours} hr drive exceeds {max_drive_hours} hr cap; "
            f"flying into {race.nearest_airport_code} reduces pre-race travel fatigue."
        )
    elif drive_hours >= 4.0:
        fatigue_notes.append(
            f"~{drive_hours} hr drive—break up legs and avoid arriving late the night before."
        )
    if race.distance_tier in {"ultra_50m", "ultra_100k"}:
        fatigue_notes.append(
            "Avoid red-eye flights or long solo drives immediately after finishing an ultra."
        )
    fatigue_note = " ".join(fatigue_notes) if fatigue_notes else "Standard pre-race travel buffer."

    all_lodging = logistics.lodging_by_race.get(race.race_id, [])
    if normalized_tier is not None:
        max_rank = tier_rank[normalized_tier]
        filtered = [opt for opt in all_lodging if tier_rank[opt.tier] <= max_rank]
    else:
        filtered = all_lodging

    if not filtered:
        return RaceTravelAndLodgingPlan(
            status="no_matching_tier",
            race_id=race.race_id,
            race_name=race.name,
            race_state=race.state,
            race_city=race.city,
            race_date=race.race_date,
            start_time_local=race.start_time_local,
            origin_state=origin,
            estimated_road_miles=road_miles,
            estimated_drive_hours=drive_hours,
            recommended_mode=recommended_mode,
            nearest_airport_code=race.nearest_airport_code,
            recommended_nights=race.overnight_stay_hint,
            travel_fatigue_note=fatigue_note,
            lodging_options=[],
            recovery_hint=(
                f"No synthetic lodging options at or below '{normalized_tier}' for "
                f"{race.name}. Retry with max_nightly_tier='mid' or 'upscale'."
            ),
        ).model_dump(mode="json")

    return RaceTravelAndLodgingPlan(
        status="ok",
        race_id=race.race_id,
        race_name=race.name,
        race_state=race.state,
        race_city=race.city,
        race_date=race.race_date,
        start_time_local=race.start_time_local,
        origin_state=origin,
        estimated_road_miles=road_miles,
        estimated_drive_hours=drive_hours,
        recommended_mode=recommended_mode,
        nearest_airport_code=race.nearest_airport_code,
        recommended_nights=race.overnight_stay_hint,
        travel_fatigue_note=fatigue_note,
        lodging_options=filtered,
    ).model_dump(mode="json")


def recommend_race_gear_checklist(
    race_id: str,
    forecast_low_f: int | None = None,
    forecast_high_f: int | None = None,
    wet_conditions: bool = False,
) -> dict[str, Any]:
    """Build a mandatory, seasonal, and distance-based trail-race gear checklist.

    Combines race-listed mandatory tags with temperature-aware layers (such as
    ice bandanas in summer heat or long sleeves, gloves, and traction in winter)
    and ultra-distance safety gear.

    Args:
        race_id: Valid ``race_id`` from ``search_trail_races_by_region``.
        forecast_low_f: Optional forecast low temp in degrees Fahrenheit.
            Defaults to the race's ``typical_low_f``.
        forecast_high_f: Optional forecast high temp in degrees Fahrenheit.
            Defaults to the race's ``typical_high_f``.
        wet_conditions: Set ``True`` when rain, stream crossings, or wet snow
            are expected.

    Returns:
        A JSON-serializable dictionary matching ``RaceGearChecklist`` or
        ``ToolErrorResponse`` when inputs are invalid.
    """
    races, error = _resolve_races([race_id])
    if error is not None or races is None:
        return error or _error(
            error_code="unknown_error",
            message="Unable to resolve race_id.",
            recovery_hint="Verify race_id using search_trail_races_by_region.",
        )
    race = races[0]

    low_f = race.typical_low_f if forecast_low_f is None else int(forecast_low_f)
    high_f = race.typical_high_f if forecast_high_f is None else int(forecast_high_f)
    if low_f > high_f:
        return _error(
            error_code="invalid_temperature_range",
            message=f"forecast_low_f ({low_f}°F) cannot exceed forecast_high_f ({high_f}°F).",
            recovery_hint="Swap low/high values or omit both to use catalog typical temps.",
        )

    items: list[GearChecklistItem] = []
    seen_items: set[str] = set()

    def _add(item: str, category: str, reason: str) -> None:
        key = item.strip().lower()
        if key not in seen_items:
            seen_items.add(key)
            items.append(
                GearChecklistItem(item=item, category=category, reason=reason)  # type: ignore[arg-type]
            )

    for tag in race.mandatory_gear_tags:
        label, reason = MANDATORY_TAG_LABELS.get(
            tag,
            (tag.replace("_", " ").capitalize(), "Listed in race mandatory gear tags."),
        )
        _add(label, "mandatory", reason)

    if high_f >= 75:
        _add("Ice bandana or packable ice packs", "seasonal_weather", f"High temp of {high_f}°F increases heat stress.")
        _add("UV sun hat and cooling arm sleeves", "seasonal_weather", "Helps reduce sun load on exposed climbs.")
        _add("Extra 16-20 oz soft flask", "seasonal_weather", "Provides fluid buffer between aid stations in heat.")

    if low_f <= 40:
        _add("Long-sleeve thermal base layer", "seasonal_weather", f"Cold start/low around {low_f}°F.")
        _add("Lightweight trail gloves", "seasonal_weather", "Protects hands during early miles and wind exposure.")
        _add("Warm beanie or earband", "seasonal_weather", "Reduces heat loss before warming up.")

    if low_f <= 32:
        _add("Microspikes or traction cleats", "seasonal_weather", "Freezing temps can create icy trail sections.")
        _add("Post-race insulated jacket for finish bag", "seasonal_weather", "Prevents rapid post-race chill.")

    if wet_conditions or (low_f <= 38 and high_f <= 48):
        _add("Waterproof hooded shell", "seasonal_weather", "Wet or chilly conditions raise hypothermia risk.")
        _add("Spare dry wool socks and anti-chafe balm", "seasonal_weather", "Helps prevent blisters in damp terrain.")

    if race.distance_tier in {"ultra_50k", "ultra_50m", "ultra_100k"}:
        _add("Compact blister/first-aid kit", "distance_safety", f"Recommended for {race.distance_label} duration on trail.")
        _add("Drop-bag spare shoes/socks and extra calories", "distance_safety", "Quick reset option mid-ultra.")

    if race.distance_tier in {"ultra_50m", "ultra_100k"}:
        _add("Headlamp plus backup light/batteries", "distance_safety", "Early start or late finish may require lighting.")
        _add("Reflective clip light or vest", "distance_safety", "Improves visibility on road crossings at dawn/dusk.")
        _add("Emergency foil bivvy/blanket", "distance_safety", "Safety buffer if stopped late on course.")

    return RaceGearChecklist(
        race_id=race.race_id,
        race_name=race.name,
        season=race.season,
        distance_label=race.distance_label,
        forecast_low_f=low_f,
        forecast_high_f=high_f,
        wet_conditions=wet_conditions,
        items=items,
        packing_note=(
            "Test all shoes, packs, nutrition layers, and weather shells on "
            "training runs or shorter test races before goal race day."
        ),
    ).model_dump(mode="json")


def confirm_and_lock_race_schedule(
    race_ids: list[str],
    goal_race_id: str,
    confirmation_note: str,
    runner_confirmed: bool = False,
) -> dict[str, Any]:
    """Human-in-the-loop gate to finalize a synthetic race schedule plan.

    Runs spacing and progression safety checks before producing a synthetic
    confirmation token. In ADK interactive runtimes, this tool is wrapped with
    ``require_confirmation=True`` so execution pauses for explicit user approval
    before finalizing. Does not book flights, hotels, or real registrations.

    Args:
        race_ids: Distinct ``race_id`` values to lock into the synthetic plan.
        goal_race_id: Primary goal ("A") ``race_id`` (must appear in ``race_ids``).
        confirmation_note: Short summary of the runner's stated intent or risk
            acknowledgment (for example ``"Approved 2027 VT build plan"``).
        runner_confirmed: Explicit boolean confirming the runner reviewed the
            plan and warnings. Defaults to ``False``.

    Returns:
        A JSON-serializable dictionary matching ``ScheduleLockResult`` or
        ``ToolErrorResponse`` when inputs are invalid.
    """
    races, error = _resolve_races(race_ids)
    if error is not None or races is None:
        return error or _error(
            error_code="unknown_error",
            message="Unable to resolve race IDs.",
            recovery_hint="Verify race_ids using search_trail_races_by_region.",
        )

    ordered = sorted(races, key=lambda race: (race.race_date, race.distance_miles))
    ordered_ids = [race.race_id for race in ordered]
    if goal_race_id.strip() not in ordered_ids:
        return _error(
            error_code="goal_race_not_in_schedule",
            message=f"goal_race_id '{goal_race_id}' is not in race_ids.",
            recovery_hint="Include goal_race_id inside race_ids before locking.",
        )

    blocking_issues: list[str] = []
    warnings: list[str] = []

    if len(ordered_ids) >= 2:
        spacing = evaluate_race_spacing(ordered_ids)
        if spacing.get("status") == "needs_adjustment":
            for pair in spacing.get("pairs", []):
                if pair["days_between"] == 0:
                    blocking_issues.append(pair["guidance"])
                elif pair["assessment"] in {"insufficient_recovery", "tight_rebuild"}:
                    warnings.append(pair["guidance"])

    progression = validate_race_progression_ladder(
        race_ids=ordered_ids,
        goal_race_id=goal_race_id.strip(),
    )
    if progression.get("status") == "needs_adjustment":
        for issue in progression.get("issues", []):
            if issue["code"] == "same_day_conflict":
                blocking_issues.append(issue["message"])
            else:
                warnings.append(issue["message"])

    if blocking_issues:
        return ScheduleLockResult(
            status="blocked_by_safety_checks",
            goal_race_id=goal_race_id.strip(),
            ordered_race_ids=ordered_ids,
            runner_confirmed=runner_confirmed,
            blocking_issues=blocking_issues,
            warnings=warnings,
            summary="Cannot lock schedule while same-day race conflicts remain.",
            next_step="Drop or swap one of the conflicting races, then re-confirm.",
        ).model_dump(mode="json")

    if not runner_confirmed:
        return ScheduleLockResult(
            status="confirmation_required",
            goal_race_id=goal_race_id.strip(),
            ordered_race_ids=ordered_ids,
            runner_confirmed=False,
            warnings=warnings,
            summary=(
                f"Ready to lock {len(ordered_ids)} synthetic race(s) targeting "
                f"{goal_race_id.strip()}. Explicit runner confirmation is required."
            ),
            next_step=(
                "Ask the user to review the race dates, travel notes, and any "
                "warnings, then re-invoke with runner_confirmed=True."
            ),
        ).model_dump(mode="json")

    digest_source = "|".join(ordered_ids) + "|" + goal_race_id.strip() + "|" + confirmation_note.strip()
    token = "TSC-" + hashlib.sha256(digest_source.encode("utf-8")).hexdigest()[:10].upper()

    return ScheduleLockResult(
        status="locked",
        goal_race_id=goal_race_id.strip(),
        ordered_race_ids=ordered_ids,
        runner_confirmed=True,
        confirmation_token=token,
        warnings=warnings,
        summary=(
            f"Synthetic race schedule locked ({token}) for {len(ordered_ids)} race(s) "
            f"targeting {goal_race_id.strip()}. No real bookings or registrations were made."
        ),
        next_step="Share the final checklist, travel summary, and training start date.",
    ).model_dump(mode="json")
