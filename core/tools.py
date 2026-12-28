"""Имена инструментов и допустимые аргументы. Те же схемы получает DeepSeek."""

from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Place = Annotated[str, Field(pattern=r"^\d{7}$")]
Clock = Annotated[str, Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]
Phrase = Annotated[str, Field(min_length=1, max_length=300)]
BoundFeature = Literal[
    "population",
    "transit_pct",
    "walk_pct",
    "bike_network",
    "bike_pct",
    "park_bike",
    "jan_f",
    "jul_f",
    "hot_days",
    "freeze_days",
    "precip_in",
]
Feature = Literal[BoundFeature, "rent"]


class Arguments(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True
    )


class Work(Arguments):
    zone: str
    start: Clock
    earliest_local: Clock

    @field_validator("zone")
    @classmethod
    def check_timezone(cls, name):
        try:
            ZoneInfo(name)
        except (ValueError, ZoneInfoNotFoundError) as error:
            raise ValueError("Expected an IANA time zone") from error
        return name


def check_value(feature, value):
    if value is None:
        return
    if feature.endswith("_pct") or feature in ("bike_network", "park_bike"):
        if not 0 <= value <= 100:
            raise ValueError("Expected 0–100")
    if feature.endswith("_days") and not 0 <= value <= 366:
        raise ValueError("Expected 0–366 days")
    if feature in ("rent", "population", "precip_in") and value < 0:
        raise ValueError("Negative value")


class Bound(Arguments):
    feature: BoundFeature
    lower: float | None = None
    upper: float | None = None

    @model_validator(mode="after")
    def check_interval(self):
        if self.lower is None and self.upper is None:
            raise ValueError("Give at least one bound")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("Incompatible bounds")
        check_value(self.feature, self.lower)
        check_value(self.feature, self.upper)
        return self


class Preference(Arguments):
    """One goal per wish. For cycling pick bike_network by default, bike_pct for work or park_bike for parks."""

    feature: Feature
    direction: Literal["min", "max", "near"]
    weight: Literal[1, 2, 3] = 2
    target: float | None = None

    @model_validator(mode="after")
    def check_target(self):
        if (self.direction == "near") != (self.target is not None):
            raise ValueError("Only near needs a target")
        check_value(self.feature, self.target)
        return self


Topic = Literal["atmosphere", "social", "nature"]


class Interests(Arguments):
    atmosphere: Phrase | None = None
    social: Phrase | None = None
    nature: Phrase | None = None


class Patch(Arguments):
    bedrooms: Literal[1, 2] | None = None
    budget_usd: int | None = Field(
        default=None, gt=0, le=100_000, description="Monthly rent <= this amount in USD"
    )
    rent_under_usd: int | None = Field(
        default=None,
        gt=1,
        le=100_001,
        exclude=True,
        description="Monthly rent strictly < this amount. Copy the original amount.",
    )
    work: Work | None = None
    beach: Literal["any", "ocean", "bay", "lake", "river"] | None = None
    interests: Interests | None = None
    preferences: list[Preference] = Field(default_factory=list)
    bounds: list[Bound] = Field(default_factory=list)
    exclude: list[Place] = Field(
        default_factory=list,
        description="Cities to remove from search results. Supply the entire exclusion list.",
    )

    @model_validator(mode="after")
    def normalize_rent(self):
        # Цены в каталоге целые. В профиле сохраняем только включительный потолок.
        if self.rent_under_usd is not None:
            cap = self.rent_under_usd - 1
            self.budget_usd = min(self.budget_usd or cap, cap)
        return self

    @field_validator("preferences", "bounds")
    @classmethod
    def distinct(cls, items):
        if len({item.feature for item in items}) != len(items):
            raise ValueError("Duplicate criterion")
        return items


class Readings(Arguments):
    """Two concrete interpretations of one vague interest, in the user's language."""

    topic: Topic
    options: list[Phrase] = Field(min_length=2, max_length=2)


class Search(Arguments):
    """Search all cities by wishes or change an existing search. Use preview for what-if requests."""

    patch: Patch
    readings: Readings | None = None
    preview: bool = False
    clear_reference: bool = False
    unverified: list[Phrase] = Field(default_factory=list, max_length=5)

    @model_validator(mode="before")
    @classmethod
    def separate_notes(cls, data):
        # Подсказки для этого хода иногда приходят внутри patch. В профиль их не сохраняем.
        patch = data.get("patch") if isinstance(data, dict) else None
        if isinstance(patch, dict):
            data = {**data, "patch": patch.copy()}
            for name in ("unverified", "readings", "preview", "clear_reference"):
                if name in patch and name not in data:
                    data[name] = data["patch"].pop(name)
        return data


class ResolveCity(Arguments):
    """Look up all named cities together. Use English names, adding state codes only if given."""

    names: list[Phrase] = Field(min_length=1, max_length=4)


class Similar(Search):
    """Find cities like a named city on given features. Put any rent discount in cheaper_pct."""

    reference: Place
    preserve: list[Feature] = Field(min_length=1)
    cheaper_pct: int | None = Field(default=None, ge=1, le=99)


class Compare(Arguments):
    """Compare two to four distinct cities without changing the profile."""

    places: list[Place] = Field(min_length=2, max_length=4)


class WhyCity(Arguments):
    """Explain rank or exclusion and suggest verified changes for this city."""

    place: Place


class Tradeoffs(Arguments):
    """Show effects of removing filters, or the minimum rent cap for N additional cities."""

    more: int = Field(
        default=0, ge=0, le=50, description="Extra cities wanted, 0 to compare filters"
    )


class Ask(Arguments):
    """Only ask for a missing requirement that blocks the task. Use city to disambiguate a named city."""

    topic: Literal[
        "city",
        "bedrooms",
        "budget",
        "work",
        "constraint",
        "unsupported",
        "preserve",
        "unknown",
        "network",
    ]
    question: Phrase | None = None
    choices: list[Phrase] = Field(default_factory=list, max_length=4)


class AskPriority(Arguments):
    """Ask which of the two proposed criteria matters more."""


class AskMeaning(Arguments):
    """Show the proposed interpretations and let the user choose without blocking results."""


class Finish(Arguments):
    """Show the computed results without asking a question."""


ACTIONS = {
    "search": Search,
    "similar": Similar,
    "compare": Compare,
    "why_city": WhyCity,
    "tradeoffs": Tradeoffs,
    "ask": Ask,
}
TOOLS = {"resolve_city": ResolveCity, **ACTIONS}
FOLLOW_UP = {"ask_priority": AskPriority, "finish": Finish}
MEANING = {"ask_meaning": AskMeaning, "finish": Finish}


def validate_call(name, args, cities, allowed=TOOLS):
    if name not in allowed:
        raise ValueError("Unexpected tool")
    call = allowed[name].model_validate(args)
    places = []
    if isinstance(call, Search):
        places.extend(call.patch.exclude)
    if isinstance(call, Similar):
        places.append(call.reference)
        if len(set(call.preserve)) != len(call.preserve):
            raise ValueError("Duplicate feature")
    if isinstance(call, Compare):
        places = call.places
        if len(set(places)) != len(places):
            raise ValueError("Duplicate city")
    if isinstance(call, WhyCity):
        places = [call.place]
    if set(places) - set(cities):
        raise ValueError("Unknown city ID")
    return call
