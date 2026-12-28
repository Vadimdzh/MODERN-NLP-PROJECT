"""Чистый расчёт по профилю. Отбор и порядок городов не зависят от LLM."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from typing import NamedTuple
from zoneinfo import ZoneInfo

from . import semantic
from .catalog import BNA, beach_for
from .tools import Patch, Preference, Search, Similar

YEAR = 2027


class NeedsInput(ValueError):
    """Нельзя однозначно выполнить расчёт. Профиль остаётся прежним."""


class Violation(NamedTuple):
    feature: str
    side: str = ""
    actual: float | str | None = None
    limit: float | str | None = None


@dataclass
class Row:
    rent: int | None
    times: dict[str, str]
    violations: list[Violation]
    contributions: dict[str, float]

    @property
    def score(self):
        return sum(self.contributions.values()) if self.contributions else None


@dataclass
class Ranking:
    profile: Patch
    ids: list[str]
    rows: dict[str, Row]


def update(profile: dict, tool: Search) -> dict:
    """Меняем только переданные поля. null снимает ограничение."""
    patch = tool.patch.model_dump(exclude_unset=True)
    if tool.patch.interests is not None:
        previous = profile.get("interests") or {}
        patch["interests"] = {**previous, **patch["interests"]}
    updated = {**profile, **patch}
    if isinstance(tool, Similar):
        updated["similar"] = tool.model_dump(include={"reference", "preserve", "cheaper_pct"})
        # «Как Сиэтл по населению» заменяет прежнее «чем больше, тем лучше».
        if updated.get("preferences"):
            updated["preferences"] = [
                p for p in updated["preferences"] if p["feature"] not in tool.preserve
            ]
    elif tool.clear_reference:
        updated.pop("similar", None)
    return updated


def effective_profile(db: dict, state: dict) -> Patch:
    """Раскрываем «как город X» в обычные числовые цели без изменения исходных условий."""
    profile = Patch.model_validate({k: v for k, v in state.items() if k != "similar"})
    similar = state.get("similar")
    needs_rent = profile.budget_usd or any(p.feature == "rent" for p in profile.preferences)
    if similar:
        needs_rent = needs_rent or similar["cheaper_pct"] or "rent" in similar["preserve"]
    if needs_rent and not profile.bedrooms:
        raise NeedsInput("bedrooms")
    if similar:
        city = db[similar["reference"]]
        rent = f"rent_{profile.bedrooms}br"
        if similar["cheaper_pct"]:
            cap = city[rent] * (100 - similar["cheaper_pct"]) // 100
            profile.budget_usd = min(profile.budget_usd or cap, cap)
        for feature in similar["preserve"]:
            if not any(p.feature == feature for p in profile.preferences):
                target = city[rent if feature == "rent" else feature]
                if target is None:
                    raise NeedsInput("network")
                profile.preferences.append(
                    Preference(feature=feature, direction="near", target=target)
                )
    return profile


@lru_cache(maxsize=256)
def shifts(zone, start, destination):
    """Все различные местные часы начала смены и по одной дате для проверки."""
    source, target = ZoneInfo(zone), ZoneInfo(destination)
    first = datetime.fromisoformat(f"{YEAR}-01-01T{start}").replace(tzinfo=source)
    samples = {}
    day = first
    while day.year == YEAR:
        local = day.astimezone(target)
        if day.utcoffset() != day.replace(fold=1).utcoffset():
            raise NeedsInput("work")
        if local.date() != day.date():
            return {}  # Смена дня исключает только этот город.
        samples.setdefault(local.strftime("%H:%M"), day.date().isoformat())
        day += timedelta(days=1)
    return dict(sorted(samples.items()))


def violations(key, city, profile, rent, times, needs_bna):
    if key in profile.exclude:
        yield Violation("excluded")
    if needs_bna and city["bike_network"] is None:
        yield Violation("network")
    if profile.beach and not beach_for(key, profile.beach):
        yield Violation("beach")
    if profile.budget_usd and rent > profile.budget_usd:
        yield Violation("rent", "upper", rent, profile.budget_usd)
    if profile.work and not times:
        yield Violation("work", "date")
    if times and min(times) < profile.work.earliest_local:
        yield Violation("work", "lower", min(times), profile.work.earliest_local)
    for bound in profile.bounds:
        value = city[bound.feature]
        if value is None:
            continue
        if bound.lower is not None and value < bound.lower:
            yield Violation(bound.feature, "lower", value, bound.lower)
        if bound.upper is not None and value > bound.upper:
            yield Violation(bound.feature, "upper", value, bound.upper)


def utility(value, preference, low, span):
    if preference.direction == "near":
        # Цель может лежать за пределами каталога. Сохраняем порядок по расстоянию.
        scale = max(span, abs(low - preference.target), abs(low + span - preference.target))
        return 1 - abs(value - preference.target) / scale
    normalized = (value - low) / span
    return normalized if preference.direction == "max" else 1 - normalized


def contributions(db, profile):
    """Балл = 100 × взвешенное среднее. Шкала строится на всех известных значениях до фильтрации."""
    weighted = {key: {} for key in db}
    total = 0
    for pref in profile.preferences:
        column = f"rent_{profile.bedrooms}br" if pref.feature == "rent" else pref.feature
        values = {k: c[column] for k, c in db.items() if c[column] is not None}
        if not values:
            continue
        low = min(values.values())
        span = max(values.values()) - low
        if span == 0:
            continue
        total += pref.weight
        for key, value in values.items():
            weighted[key][pref.feature] = pref.weight * utility(value, pref, low, span)

    if profile.interests:
        for topic, phrase in profile.interests.model_dump(exclude_none=True).items():
            matches = semantic.match(topic, phrase)
            total += 2
            for key in db:
                weighted[key][topic] = 2 * matches[key]

    for items in weighted.values():
        for feature in items:
            items[feature] = 100 * items[feature] / total
    return weighted


def rank(db: dict, state: dict) -> Ranking:
    profile = effective_profile(db, state)
    needs_bna = any(item.feature in BNA for item in [*profile.bounds, *profile.preferences])
    scores = contributions(db, profile)
    rows, eligible = {}, []
    reference = (state.get("similar") or {}).get("reference")
    for key, city in db.items():
        rent = city[f"rent_{profile.bedrooms}br"] if profile.bedrooms else None
        work = profile.work
        times = shifts(work.zone, work.start, city["tz"]) if work else {}
        reasons = list(violations(key, city, profile, rent, times, needs_bna))
        if needs_bna and city["bike_network"] is None:
            scores[key] = {}
        if key == reference:
            reasons.append(Violation("excluded"))
        rows[key] = Row(rent, times, reasons, scores[key])
        if not reasons:
            eligible.append(key)

    if eligible and rows[eligible[0]].score is not None:
        eligible.sort(key=lambda k: (-rows[k].score, rows[k].rent or 0, k))
    else:
        eligible.sort(key=lambda k: db[k]["label"])
    return Ranking(profile, eligible, rows)
