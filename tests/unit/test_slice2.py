"""Deterministic unit tests for Slice 2 tools and runtime guardrails."""

from __future__ import annotations

from types import SimpleNamespace

from app.guardrails import (
    policy_after_model_callback,
    safety_before_model_callback,
    validate_tool_args_before_tool_callback,
)
from app.tools import (
    calculate_training_block_schedule,
    confirm_and_lock_race_schedule,
    estimate_race_fueling_plan,
    recommend_race_gear_checklist,
    search_race_travel_and_lodging,
)


def test_training_block_ok_and_compressed() -> None:
    ok_plan = calculate_training_block_schedule(
        race_id="granite-notch-50k-2027",
        start_date="2027-01-11",
        current_weekly_miles=22.0,
    )
    assert ok_plan["status"] == "ok"
    assert ok_plan["total_weeks"] >= 12
    assert ok_plan["taper_weeks"] == 2
    assert ok_plan["weeks"][-1]["phase"] == "race_week"

    short_plan = calculate_training_block_schedule(
        race_id="granite-notch-50k-2027",
        start_date="2027-04-24",
        current_weekly_miles=20.0,
    )
    assert short_plan["status"] == "compressed_timeline"
    assert short_plan["warnings"]


def test_training_block_errors() -> None:
    bad_date = calculate_training_block_schedule(
        race_id="granite-notch-50k-2027",
        start_date="01/15/2027",
        current_weekly_miles=20.0,
    )
    assert bad_date["status"] == "error"
    assert bad_date["error_code"] == "invalid_start_date"

    after_race = calculate_training_block_schedule(
        race_id="granite-notch-50k-2027",
        start_date="2027-06-01",
        current_weekly_miles=20.0,
    )
    assert after_race["status"] == "error"
    assert after_race["error_code"] == "start_date_not_before_race"


def test_fueling_plan_uses_us_hybrid_units_and_heat_adjustment() -> None:
    cool = estimate_race_fueling_plan(
        race_id="basalt-freeze-25k-2027",
        estimated_hours=4.0,
        expected_high_f=38,
        sweat_profile="moderate",
    )
    assert cool["status"] == "ok"
    assert "oz/hr" in cool["fluids_oz_per_hour_range"]
    assert "g/hr" in cool["carbs_g_per_hour_range"]
    assert "mg/hr" in cool["sodium_mg_per_hour_range"]
    assert cool["fluids_oz_per_hour_range"] == "14-20 oz/hr"

    hot = estimate_race_fueling_plan(
        race_id="canyon-ember-50k-2027",
        estimated_hours=7.0,
        expected_high_f=85,
        sweat_profile="heavy",
    )
    assert hot["status"] == "ok"
    assert hot["fluids_oz_per_hour_range"] == "26-32 oz/hr"
    assert hot["sodium_mg_per_hour_range"] == "900-1150 mg/hr"
    assert hot["carbs_g_per_hour_range"] == "60-90 g/hr"


def test_fueling_plan_errors() -> None:
    bad_sweat = estimate_race_fueling_plan(
        race_id="canyon-ember-50k-2027",
        sweat_profile="extreme",
    )
    assert bad_sweat["status"] == "error"
    assert bad_sweat["error_code"] == "invalid_sweat_profile"


def test_travel_drive_vs_fly_and_lodging_tiers() -> None:
    drive = search_race_travel_and_lodging(
        race_id="pine-hollow-half-2027",
        origin_state="SC",
        max_drive_hours=5.5,
    )
    assert drive["status"] == "ok"
    assert drive["recommended_mode"] == "drive"
    assert drive["lodging_options"]

    fly = search_race_travel_and_lodging(
        race_id="silver-pass-100k-2027",
        origin_state="VT",
        max_drive_hours=5.5,
        max_nightly_tier="budget",
    )
    assert fly["status"] == "ok"
    assert fly["recommended_mode"] == "fly"
    assert fly["nearest_airport_code"] == "DEN"
    assert all(opt["tier"] == "budget" for opt in fly["lodging_options"])

    no_budget = search_race_travel_and_lodging(
        race_id="canyon-ember-50k-2027",
        origin_state="AZ",
        max_nightly_tier="budget",
    )
    assert no_budget["status"] == "no_matching_tier"
    assert no_budget["recovery_hint"]


def test_gear_checklist_summer_vs_winter() -> None:
    summer = recommend_race_gear_checklist(
        race_id="canyon-ember-50k-2027",
        forecast_low_f=55,
        forecast_high_f=86,
    )
    assert summer["status"] == "ok"
    summer_items = " ".join(entry["item"].lower() for entry in summer["items"])
    assert "ice" in summer_items

    winter = recommend_race_gear_checklist(
        race_id="basalt-freeze-25k-2027",
        forecast_low_f=25,
        forecast_high_f=36,
        wet_conditions=True,
    )
    assert winter["status"] == "ok"
    winter_items = " ".join(entry["item"].lower() for entry in winter["items"])
    assert "gloves" in winter_items
    assert "long-sleeve" in winter_items
    assert "microspikes" in winter_items


def test_gear_checklist_bad_temp_range() -> None:
    bad = recommend_race_gear_checklist(
        race_id="basalt-freeze-25k-2027",
        forecast_low_f=80,
        forecast_high_f=40,
    )
    assert bad["status"] == "error"
    assert bad["error_code"] == "invalid_temperature_range"


def test_confirm_and_lock_hitl_gate() -> None:
    needs_confirm = confirm_and_lock_race_schedule(
        race_ids=["granite-notch-50k-2027", "cinder-ridge-50m-2027"],
        goal_race_id="cinder-ridge-50m-2027",
        confirmation_note="Draft VT 2027 build",
        runner_confirmed=False,
    )
    assert needs_confirm["status"] == "confirmation_required"
    assert needs_confirm["confirmation_token"] is None

    locked = confirm_and_lock_race_schedule(
        race_ids=["granite-notch-50k-2027", "cinder-ridge-50m-2027"],
        goal_race_id="cinder-ridge-50m-2027",
        confirmation_note="Approved VT 2027 build",
        runner_confirmed=True,
    )
    assert locked["status"] == "locked"
    assert locked["confirmation_token"].startswith("TSC-")


def test_guardrail_callbacks() -> None:
    med_req = SimpleNamespace(
        contents=[
            SimpleNamespace(
                role="user",
                parts=[SimpleNamespace(text="I have chest pain during runs, clear me to race?")],
            )
        ]
    )
    ctx = SimpleNamespace(agent_name="trail_stride_concierge")
    override = safety_before_model_callback(callback_context=ctx, llm_request=med_req)
    assert override is not None
    assert "cannot diagnose" in override.content.parts[0].text.lower()

    normal_req = SimpleNamespace(
        contents=[
            SimpleNamespace(
                role="user",
                parts=[SimpleNamespace(text="Find a 50K in Vermont.")],
            )
        ]
    )
    assert safety_before_model_callback(callback_context=ctx, llm_request=normal_req) is None

    resp = SimpleNamespace(
        content=SimpleNamespace(
            parts=[SimpleNamespace(text="Consider Granite Notch 50K on 2027-05-15.")]
        )
    )
    assert policy_after_model_callback(callback_context=ctx, llm_response=resp) is None
    assert "synthetic" in resp.content.parts[0].text.lower()

    tool = SimpleNamespace(name="confirm_and_lock_race_schedule")
    blocked = validate_tool_args_before_tool_callback(
        tool=tool,
        args={"race_ids": [], "goal_race_id": ""},
        tool_context=SimpleNamespace(),
    )
    assert blocked is not None
    assert blocked["status"] == "error"
