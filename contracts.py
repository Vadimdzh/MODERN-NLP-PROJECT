"""CityMatch 1.0. Executable tool contracts only. No API calls or application logic."""
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Place = Annotated[str, Field(pattern=r"^[0-9]{7}$")]
Clock = Annotated[str, Field(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")]
Feature = Literal["rent", "population", "transit_pct", "walk_pct", "bike_pct","bike_network","park_bike",
                  "jan_f", "jul_f", "hot_days", "freeze_days", "precip_in"]
Limit = Annotated[int, Field(gt=0, le=100000)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Work(Contract):
    zone: str
    start: Clock
    earliest_local: Clock

    @field_validator("zone")
    @classmethod
    def iana_name(cls, name: str):
        try:
            ZoneInfo(name)
        except (ValueError, ZoneInfoNotFoundError) as err:
            raise ValueError("Invalid IANA timezone") from err
        return name


class Range(Contract):
    feature: Feature
    lower: float | None = None
    upper: float | None = None

    @model_validator(mode="after")
    def valid_bounds(self):
        if self.lower is None and self.upper is None:
            raise ValueError("At least one bound needed")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("Incompatible bounds")
        if self.feature == "rent":
            raise ValueError("Use budget_usd for rent ceiling")
        for value in (self.lower, self.upper):
            if value is not None:
                check_units(self.feature, value)
        return self


def check_units(feature: str, value: float):
    if feature in ("bike_network","park_bike") and not 0 <= value <= 100:
        raise ValueError("Invalid network score")
    if feature.endswith('_pct') and not 0 <= value <= 100:
        raise ValueError("Invalid percentage")
    if feature.endswith('_days') and not 0 <= value <= 366:
        raise ValueError("Invalid day count")
    if feature in ("rent", "population", "precip_in") and value < 0:
        raise ValueError("Negative value")


class Preference(Contract):
    feature: Feature
    direction: Literal["min", "max", "near"]
    target: float | None = None
    weight: Literal[1, 2, 3]

    @model_validator(mode="after")
    def valid_target(self):
        if (self.direction == "near") != (self.target is not None):
            raise ValueError("Only near needs a target")
        if self.target is not None:
            check_units(self.feature, self.target)
        return self


Phrase = Annotated[str, Field(min_length=1,max_length=300,pattern=r"\S")]


class Interests(Contract):
    atmosphere: Phrase | None = None
    social: Phrase | None = None
    nature: Phrase | None = None


class ProfilePatch(Contract):
    interests: Interests | None = None
    beach: Literal["any", "ocean", "bay", "lake", "river"] | None = None
    bedrooms: Literal[1, 2] | None = None
    budget_usd: Limit | None = None
    work: Work | None = None
    bounds: list[Range] | None = None
    preferences: list[Preference] | None = None
    exclude: list[Place] | None = None

    @model_validator(mode="after")
    def distinct(self):
        for items in (self.bounds, self.preferences):
            if items and len({v.feature for v in items}) != len(items):
                raise ValueError("Duplicate criterion")
        return self


class Search(Contract):
    patch: ProfilePatch
    preview: bool = False
    unverified: list[Literal["atmosphere", "social", "schools", "safety", "jobs", "nature",
                            "tax", "health", "mobility", "other"]] = Field(default_factory=list)


class Similar(Search):
    reference: Place
    preserve: list[Feature] = Field(min_length=1, max_length=10)
    cheaper_pct: int | None = Field(default=None, ge=1, le=99)


class Compare(Contract):
    places: list[Place] = Field(min_length=2, max_length=4)

    @field_validator("places")
    @classmethod
    def unique_places(cls, v):
        if len(set(v)) != len(v):
            raise ValueError("Duplicate city")
        return v


class Why(Contract):
    place: Place


class Ask(Contract):
    topic: Literal["city", "bedrooms", "budget", "work", "priority", "constraint", "unsupported", "preserve", "unknown"]
    choices: list[str] = Field(default_factory=list, max_length=4)


class ResultAction(Contract):
    result_id: str = Field(pattern=r"^r[0-9]+$")


TOOLS = {"search": Search, "similar": Similar, "compare": Compare, "why_city": Why,
         "ask": Ask, "propose_relaxations": ResultAction, "finish": ResultAction}


def validate_call(name: str, args: dict, places: set[str]) -> Contract:
    if name not in TOOLS:
        raise ValueError("Unknown tool")
    call = TOOLS[name].model_validate(args)
    ids = []
    if isinstance(call, Search):
        ids.extend(call.patch.exclude or [])
    if isinstance(call, Similar):
        if len(set(call.preserve)) != len(call.preserve):
            raise ValueError("Duplicate preservation criterion")
        ids.append(call.reference)
    if isinstance(call, Compare):
        ids.extend(call.places)
    if isinstance(call, Why):
        ids.append(call.place)
    if set(ids) - places:
        raise ValueError("Unknown place")
    return call
