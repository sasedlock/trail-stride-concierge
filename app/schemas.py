"""Pydantic schemas for trail-stride-concierge tool inputs and outputs.

Units follow the trail-race hybrid convention:
- Display race distances use standard labels (10K, Half, 25K, 50K, 50M, 100K)
  paired with ``distance_miles`` for deterministic math.
- Elevation gain is in feet, temperatures in degrees Fahrenheit, and durations
  in hours or days.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DistanceTier = Literal[
    "short",
    "sub_ultra",
    "ultra_50k",
    "ultra_50m",
    "ultra_100k",
]
Season = Literal["spring", "summer", "fall", "winter"]
Region = Literal["northeast", "southeast", "rockies", "southwest", "west"]
RegistrationStatus = Literal["open", "waitlist", "closed"]
OvernightStayHint = Literal[
    "optional_night_before",
    "night_before",
    "night_before_and_after",
]


class TrailRace(BaseModel):
    """Single synthetic trail-race record from the local catalog."""

    model_config = ConfigDict(extra="forbid")

    race_id: str = Field(..., min_length=3, description="Unique slug identifier.")
    name: str = Field(..., min_length=3, description="Fictional race display name.")
    state: str = Field(
        ...,
        min_length=2,
        max_length=2,
        description="Two-letter US state postal code (uppercase).",
    )
    region: Region = Field(..., description="Broad US trail-running region.")
    city: str = Field(..., description="Fictional nearby host town.")
    race_date: date = Field(..., description="Scheduled race date (YYYY-MM-DD).")
    season: Season = Field(..., description="Expected climate season.")
    distance_label: str = Field(
        ..., description="Hybrid race label such as 10K, Half, 25K, 50K, 50M, or 100K."
    )
    distance_miles: float = Field(
        ..., gt=0, description="Race distance in miles for math and progression checks."
    )
    distance_tier: DistanceTier = Field(
        ..., description="Bucket used for recovery and progression rules."
    )
    elevation_gain_ft: int = Field(
        ..., ge=0, description="Total vertical climb in feet."
    )
    cutoff_hours: float = Field(..., gt=0, description="Official course cutoff in hours.")
    start_time_local: str = Field(..., description="Local start time (HH:MM, 24-hour).")
    typical_low_f: int = Field(..., description="Typical race-day low temp (°F).")
    typical_high_f: int = Field(..., description="Typical race-day high temp (°F).")
    terrain: str = Field(..., description="Short summary of trail surface and profile.")
    nearest_airport_code: str = Field(
        ..., min_length=3, max_length=3, description="Nearest hub airport IATA code."
    )
    overnight_stay_hint: OvernightStayHint = Field(
        ..., description="Baseline lodging expectation for traveling runners."
    )
    mandatory_gear_tags: list[str] = Field(
        default_factory=list,
        description="Tags used by future seasonal/mandatory gear checklist tools.",
    )
    registration_status: RegistrationStatus = Field(
        ..., description="Current synthetic registration state."
    )


class RaceCatalog(BaseModel):
    """Top-level wrapper for ``app/data/synthetic_races.json``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    data_source: Literal["synthetic"]
    disclaimer: str
    units: dict[str, str]
    races: list[TrailRace] = Field(..., min_length=1)


class ToolErrorResponse(BaseModel):
    """Structured error payload returned to the LLM instead of raising exceptions."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"
    error_code: str = Field(..., description="Stable machine-readable error code.")
    message: str = Field(..., description="Plain-English explanation of what went wrong.")
    recovery_hint: str = Field(
        ..., description="Concrete next step or corrected input the model can use."
    )


class RaceSearchInput(BaseModel):
    """Validated search parameters for ``search_trail_races_by_region``."""

    model_config = ConfigDict(extra="forbid")

    state: str | None = Field(
        default=None, description="Optional two-letter US state code (e.g., CO, VT)."
    )
    region: Region | None = Field(
        default=None,
        description="Optional region: northeast, southeast, rockies, southwest, or west.",
    )
    distance_label: str | None = Field(
        default=None,
        description="Optional distance label (10K, Half, 25K, 50K, 50M, 100K).",
    )
    min_distance_miles: float | None = Field(
        default=None, ge=0, description="Minimum distance filter in miles."
    )
    max_distance_miles: float | None = Field(
        default=None, gt=0, description="Maximum distance filter in miles."
    )
    start_date: date | None = Field(
        default=None, description="Inclusive earliest race date (YYYY-MM-DD)."
    )
    end_date: date | None = Field(
        default=None, description="Inclusive latest race date (YYYY-MM-DD)."
    )
    season: Season | None = Field(
        default=None, description="Optional season: spring, summer, fall, or winter."
    )

    @model_validator(mode="after")
    def validate_ranges(self) -> RaceSearchInput:
        if (
            self.min_distance_miles is not None
            and self.max_distance_miles is not None
            and self.min_distance_miles > self.max_distance_miles
        ):
            raise ValueError(
                "min_distance_miles cannot be greater than max_distance_miles."
            )
        if (
            self.start_date is not None
            and self.end_date is not None
            and self.start_date > self.end_date
        ):
            raise ValueError("start_date cannot be after end_date.")
        return self


class RaceSearchResponse(BaseModel):
    """Validated response for ``search_trail_races_by_region``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "no_matches"]
    data_source: Literal["synthetic"] = "synthetic"
    applied_filters: dict[str, str | float]
    match_count: int = Field(..., ge=0)
    races: list[TrailRace]
    available_states: list[str]
    available_regions: list[str]
    available_distances: list[str]
    message: str
    recovery_hint: str | None = None


class RaceSpacingPair(BaseModel):
    """Recovery and rebuild assessment between two consecutive races."""

    model_config = ConfigDict(extra="forbid")

    first_race_id: str
    first_race_name: str
    first_race_date: date
    first_distance_label: str
    second_race_id: str
    second_race_name: str
    second_race_date: date
    second_distance_label: str
    days_between: int = Field(..., ge=0)
    min_recovery_days: int = Field(..., ge=0)
    recommended_gap_days: int = Field(..., ge=0)
    assessment: Literal["insufficient_recovery", "tight_rebuild", "adequate"]
    guidance: str


class RaceSpacingReport(BaseModel):
    """Validated response for ``evaluate_race_spacing``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["adequate", "needs_adjustment"]
    input_was_reordered: bool
    ordered_race_ids: list[str]
    pairs: list[RaceSpacingPair]
    overall_summary: str
    recovery_hint: str | None = None


class ProgressionIssue(BaseModel):
    """Single progression or tune-up race finding."""

    model_config = ConfigDict(extra="forbid")

    severity: Literal["blocker", "warning"]
    code: str
    message: str
    recovery_hint: str


class PrepRaceSummary(BaseModel):
    """Compact summary of a race scheduled before the goal race."""

    model_config = ConfigDict(extra="forbid")

    race_id: str
    name: str
    race_date: date
    distance_label: str
    distance_miles: float
    days_before_goal: int = Field(..., ge=0)


class ProgressionValidationReport(BaseModel):
    """Validated response for ``validate_race_progression_ladder``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["valid", "needs_adjustment"]
    goal_race_id: str
    goal_race_name: str
    goal_distance_label: str
    goal_distance_miles: float
    current_longest_completed_miles: float = Field(..., ge=0)
    ordered_race_ids: list[str]
    prep_races_before_goal: list[PrepRaceSummary]
    issues: list[ProgressionIssue]
    summary: str
