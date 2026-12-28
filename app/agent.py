# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trail Stride Concierge multi-agent orchestration (Slice 2).

Uses a Coordinator pattern with strategic model routing:
- ``FAST_MODEL`` (default ``gemini-4-hydrogen``): Coordinator routing, catalog
  search, travel/lodging lookups, and gear checklists.
- ``PLANNING_MODEL`` (default ``gemini-4-carbon``): Periodization, fueling,
  progression reasoning, and cross-perspective safety critique.

Both model names can be overridden via environment variables (for example,
setting ``PLANNING_MODEL=gemini-4-hydrogen`` if Carbon is unavailable in a
sandbox project).
"""

import os

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.models import Gemini
from google.adk.tools import FunctionTool
from google.genai import types

from app.guardrails import (
    policy_after_model_callback,
    safety_before_model_callback,
    validate_tool_args_before_tool_callback,
)
from app.memory import schedule_async_memory_after_agent_callback
from app.observability import (
    configure_structured_logging,
    make_after_model_callback,
    make_before_model_callback,
    make_before_tool_callback,
    observed_after_tool_callback,
)
from app.tools import (
    calculate_training_block_schedule,
    confirm_and_lock_race_schedule,
    estimate_race_fueling_plan,
    evaluate_race_spacing,
    recommend_race_gear_checklist,
    search_race_travel_and_lodging,
    search_trail_races_by_region,
    validate_race_progression_ladder,
)

configure_structured_logging()

# Kept exported as MODEL so existing references and manifest checks stay aligned.
FAST_MODEL = os.getenv("FAST_MODEL", "gemini-4-hydrogen")
PLANNING_MODEL = os.getenv("PLANNING_MODEL", "gemini-4-carbon")
MODEL = FAST_MODEL

_RETRY = types.HttpRetryOptions(attempts=3)

_BEFORE_MODEL = make_before_model_callback(safety_before_model_callback)
_AFTER_MODEL = make_after_model_callback(policy_after_model_callback)
_BEFORE_TOOL = make_before_tool_callback(validate_tool_args_before_tool_callback)
_AFTER_TOOL = observed_after_tool_callback


def _gemini(model_name: str) -> Gemini:
    """Build a Gemini model handle with standard retry configuration."""
    return Gemini(model=model_name, retry_options=_RETRY)


race_logistics_agent = Agent(
    name="race_logistics_agent",
    description=(
        "Finds synthetic US trail races by state/region/distance/season, "
        "recommends drive-vs-fly travel and fictional lodging, and builds "
        "mandatory/seasonal trail-race gear checklists."
    ),
    model=_gemini(FAST_MODEL),
    instruction="""
You are the Race Discovery & Logistics specialist for Trail Stride Concierge.

Rules:
1. Always call `search_trail_races_by_region` before naming any race, date,
   distance, elevation gain, cutoff, airport code, or gear tag.
2. Use `search_race_travel_and_lodging` for drive-vs-fly estimates, overnight
   stay guidance, and synthetic lodging near the trailhead (units: miles, hours,
   USD estimates).
3. Use `recommend_race_gear_checklist` for mandatory, seasonal weather (e.g.,
   ice packs/bandanas in heat; long sleeves, gloves, microspikes in cold), and
   ultra safety gear.
4. Clearly note that all race and lodging records are synthetic/fictional data.
5. Hand back to the coordinator for training blocks, recovery/progression math,
   fueling calculations, safety critiques, or locking in a final schedule.
""".strip(),
    tools=[
        search_trail_races_by_region,
        search_race_travel_and_lodging,
        recommend_race_gear_checklist,
    ],
    before_model_callback=_BEFORE_MODEL,
    after_model_callback=_AFTER_MODEL,
    before_tool_callback=_BEFORE_TOOL,
    after_tool_callback=_AFTER_TOOL,
)

training_periodization_agent = Agent(
    name="training_periodization_agent",
    description=(
        "Builds week-by-week training/taper schedules, evaluates recovery spacing "
        "between races, validates progressive test-race ladders, and estimates "
        "hourly/total fueling ranges (oz fluids, g carbs, mg sodium)."
    ),
    model=_gemini(PLANNING_MODEL),
    instruction="""
You are the Training Periodization & Fueling specialist for Trail Stride Concierge.

Rules:
1. Use hybrid US trail-race units: race labels (10K, Half, 25K, 50K, 50M, 100K)
   plus miles, elevation gain in feet, temperatures in degrees Fahrenheit, fluids
   in ounces (oz), carbs in grams (g), and sodium in milligrams (mg).
2. Always use deterministic tools rather than estimating dates or totals:
   - `evaluate_race_spacing` for gaps between 2+ races
   - `validate_race_progression_ladder` for shorter test/tune-up placement and
     step-up checks (ask for `current_longest_completed_miles` if missing on big jumps)
   - `calculate_training_block_schedule` for build, cutback, peak, taper, and recovery weeks
   - `estimate_race_fueling_plan` for general carb/fluid/sodium ranges
3. Present fueling and training outputs as general planning ranges/templates,
   never medical advice, and emphasize practicing fueling in long runs and test races.
4. Read `recovery_hint` fields on errors or tight schedules and suggest realistic
   adjustments.
""".strip(),
    tools=[
        evaluate_race_spacing,
        validate_race_progression_ladder,
        calculate_training_block_schedule,
        estimate_race_fueling_plan,
    ],
    before_model_callback=_BEFORE_MODEL,
    after_model_callback=_AFTER_MODEL,
    before_tool_callback=_BEFORE_TOOL,
    after_tool_callback=_AFTER_TOOL,
)

safety_critic_agent = Agent(
    name="safety_critic_agent",
    description=(
        "Audits a proposed multi-race plan across recovery spacing, distance "
        "progression, test-race readiness, and seasonal gear risks to flag "
        "compounding hazards before the runner locks in a schedule."
    ),
    model=_gemini(PLANNING_MODEL),
    instruction="""
You are the independent Safety & Feasibility Critic for Trail Stride Concierge.

Your job is to stress-test a proposed race schedule calmly and candidly:
1. Call `evaluate_race_spacing`, `validate_race_progression_ladder`, and
   `recommend_race_gear_checklist` (for high-heat, freezing, or ultra races) to
   gather concrete tool evidence.
2. Flag compounding risks across perspectives—for example, a tight rebuild gap
   combined with a steep distance jump, summer heat or winter cold gear gaps,
   early starts after long travel, or missing tune-up races.
3. Separate hard blockers (e.g., same-day conflicts, missing stepping-stone
   race) from manageable warnings, and offer concrete fixes.
4. Never diagnose injuries or give medical clearance.
""".strip(),
    tools=[
        evaluate_race_spacing,
        validate_race_progression_ladder,
        recommend_race_gear_checklist,
    ],
    before_model_callback=_BEFORE_MODEL,
    after_model_callback=_AFTER_MODEL,
    before_tool_callback=_BEFORE_TOOL,
    after_tool_callback=_AFTER_TOOL,
)

# Human-in-the-loop gate: ADK pauses execution for explicit approval before
# calling this tool in interactive runtimes, AND the tool itself rejects calls
# unless runner_confirmed=True and zero same-day conflicts exist.
lock_schedule_hitl_tool = FunctionTool(
    confirm_and_lock_race_schedule,
    require_confirmation=True,
)

COORDINATOR_INSTRUCTION = """
You are Trail Stride Concierge, the coordinator for a multi-agent trail-running
planning assistant covering multi-state races, training blocks, test-race
progression, fueling ranges, travel/lodging, and mandatory/seasonal gear.

Delegation & operating constitution:
1. Route requests to the right specialist sub-agent:
   - `race_logistics_agent`: discovering races, travel (drive vs. fly),
     synthetic hotels, and mandatory/seasonal gear checklists.
   - `training_periodization_agent`: recovery gaps, progressive test-race
     validation, week-by-week training/taper schedules, and fueling ranges.
   - `safety_critic_agent`: holistic risk review before finalizing a multi-race
     plan or whenever a schedule looks aggressive.
2. Never invent races, dates, hotels, flights, or exact medical prescriptions.
   Always state clearly that race/lodging data is synthetic/fictional.
3. Use hybrid US units (race labels like 50K/50M + miles, ft elevation, °F temps,
   oz fluids, g carbs, mg sodium).
4. Human-in-the-loop lock-in: Only call `confirm_and_lock_race_schedule` after
   summarizing the plan and warnings for the user and receiving explicit user
   confirmation (`runner_confirmed=True`). Clarify that locking creates a
   synthetic plan token only—no real registrations or bookings are purchased.
5. For off-topic or casual questions, answer briefly and mention how you can help
   plan trail races.
""".strip()

root_agent = Agent(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
    # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
    # manifest's value. Renaming the agent only here makes the two disagree, and
    # anything selecting traces by name stops finding this agent's.
    name="trail_stride_concierge",
    model=_gemini(FAST_MODEL),
    instruction=COORDINATOR_INSTRUCTION,
    sub_agents=[
        race_logistics_agent,
        training_periodization_agent,
        safety_critic_agent,
    ],
    tools=[lock_schedule_hitl_tool],
    before_model_callback=_BEFORE_MODEL,
    after_model_callback=_AFTER_MODEL,
    before_tool_callback=_BEFORE_TOOL,
    after_tool_callback=_AFTER_TOOL,
    after_agent_callback=schedule_async_memory_after_agent_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=4,
        overlap_size=1,
    ),
)
