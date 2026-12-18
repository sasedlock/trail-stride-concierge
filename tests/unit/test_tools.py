"""Deterministic unit tests for Slice 1 Trail Stride Concierge tools."""

from __future__ import annotations

from app.tools import (
    evaluate_race_spacing,
    search_trail_races_by_region,
    validate_race_progression_ladder,
)


def test_search_by_state_case_insensitive() -> None:
    result = search_trail_races_by_region(state="vt")
    assert result["status"] == "ok"
    assert result["data_source"] == "synthetic"
    assert result["match_count"] == 3
    assert all(race["state"] == "VT" for race in result["races"])


def test_search_by_distance_label_and_region() -> None:
    result = search_trail_races_by_region(region="southwest", distance_label="50k")
    assert result["status"] == "ok"
    assert result["match_count"] == 2
    assert {race["state"] for race in result["races"]} == {"UT", "AZ"}


def test_search_no_matches_returns_facets_and_hint() -> None:
    result = search_trail_races_by_region(state="FL")
    assert result["status"] == "no_matches"
    assert result["match_count"] == 0
    assert result["races"] == []
    assert "CO" in result["available_states"]
    assert result["recovery_hint"]


def test_search_invalid_inputs_return_guided_errors() -> None:
    bad_state = search_trail_races_by_region(state="Colorado")
    assert bad_state["status"] == "error"
    assert bad_state["error_code"] == "invalid_state_code"

    bad_range = search_trail_races_by_region(
        min_distance_miles=50.0,
        max_distance_miles=10.0,
    )
    assert bad_range["status"] == "error"
    assert bad_range["error_code"] == "invalid_search_filter"

    bad_dates = search_trail_races_by_region(
        start_date="2027-08-01",
        end_date="2027-05-01",
    )
    assert bad_dates["status"] == "error"
    assert bad_dates["error_code"] == "invalid_search_filter"


def test_evaluate_race_spacing_reorders_and_flags_insufficient_recovery() -> None:
    result = evaluate_race_spacing(
        ["canyon-ember-50k-2027", "red-mesa-50k-2027"]
    )
    assert result["status"] == "needs_adjustment"
    assert result["input_was_reordered"] is True
    assert result["ordered_race_ids"] == [
        "red-mesa-50k-2027",
        "canyon-ember-50k-2027",
    ]
    pair = result["pairs"][0]
    assert pair["days_between"] == 14
    assert pair["assessment"] == "insufficient_recovery"


def test_evaluate_race_spacing_adequate_and_tight() -> None:
    adequate = evaluate_race_spacing(
        ["pine-hollow-half-2027", "blue-laurel-25k-2027"]
    )
    assert adequate["status"] == "adequate"
    assert adequate["pairs"][0]["days_between"] == 35
    assert adequate["pairs"][0]["assessment"] == "adequate"

    tight = evaluate_race_spacing(
        ["fog-ridge-50k-2027", "cedar-mist-50m-2027"]
    )
    assert tight["status"] == "needs_adjustment"
    assert tight["pairs"][0]["days_between"] == 21
    assert tight["pairs"][0]["assessment"] == "tight_rebuild"


def test_evaluate_race_spacing_errors() -> None:
    too_few = evaluate_race_spacing(["red-mesa-50k-2027"])
    assert too_few["status"] == "error"
    assert too_few["error_code"] == "insufficient_races"

    dup = evaluate_race_spacing(["red-mesa-50k-2027", "red-mesa-50k-2027"])
    assert dup["status"] == "error"
    assert dup["error_code"] == "duplicate_race_id"

    unknown = evaluate_race_spacing(["red-mesa-50k-2027", "fake-race-2027"])
    assert unknown["status"] == "error"
    assert unknown["error_code"] == "unknown_race_id"


def test_progression_valid_50k_to_50m_build() -> None:
    result = validate_race_progression_ladder(
        race_ids=["granite-notch-50k-2027", "cinder-ridge-50m-2027"],
        goal_race_id="cinder-ridge-50m-2027",
        current_longest_completed_miles=15.5,
    )
    assert result["status"] == "valid"
    assert result["issues"] == []
    assert result["prep_races_before_goal"][0]["days_before_goal"] == 35


def test_progression_flags_missing_bridge_for_100k() -> None:
    result = validate_race_progression_ladder(
        race_ids=["timberline-25k-2027", "silver-pass-100k-2027"],
        current_longest_completed_miles=15.5,
    )
    assert result["status"] == "needs_adjustment"
    codes = {issue["code"] for issue in result["issues"]}
    assert "missing_stepping_stone_race" in codes


def test_progression_flags_prep_race_too_close() -> None:
    result = validate_race_progression_ladder(
        race_ids=["fog-ridge-50k-2027", "cedar-mist-50m-2027"],
        goal_race_id="cedar-mist-50m-2027",
        current_longest_completed_miles=31.1,
    )
    assert result["status"] == "needs_adjustment"
    codes = {issue["code"] for issue in result["issues"]}
    assert "prep_race_too_close" in codes


def test_progression_invalid_inputs() -> None:
    bad_goal = validate_race_progression_ladder(
        race_ids=["timberline-25k-2027"],
        goal_race_id="silver-pass-100k-2027",
    )
    assert bad_goal["status"] == "error"
    assert bad_goal["error_code"] == "goal_race_not_in_schedule"

    bad_dist = validate_race_progression_ladder(
        race_ids=["timberline-25k-2027"],
        current_longest_completed_miles=-5.0,
    )
    assert bad_dist["status"] == "error"
    assert bad_dist["error_code"] == "invalid_completed_distance"
