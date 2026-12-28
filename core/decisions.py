"""Что спросить или предложить после поиска. Все варианты перепроверяются на каталоге."""

from dataclasses import dataclass
from itertools import combinations

from .ranking import Violation, rank


@dataclass
class Priority:
    pair: tuple[str, str]
    top3: tuple[list[str], list[str]]


def prefer(state, winner, loser):
    weights = {winner: 3, loser: 1}
    prefs = [
        {**p, "weight": weights.get(p["feature"], p.get("weight", 2))} for p in state["preferences"]
    ]
    return {**state, "preferences": prefs}


def priority_question(db, state, answered=(), *, include_stable=False):
    """Задаём вопрос, только если ответ меняет лидера или хотя бы два места в тройке."""
    features = sorted(p["feature"] for p in state.get("preferences", []) if p.get("weight", 2) == 2)
    best = None
    best_effect = (False, 0)
    for a, b in combinations(features, 2):
        if (a, b) in answered:
            continue
        left = rank(db, prefer(state, a, b)).ids[:3]
        right = rank(db, prefer(state, b, a)).ids[:3]
        if len(left) < 2:
            continue
        leader_changed = left[0] != right[0]
        replacements = len(set(left) - set(right))
        if not include_stable and not leader_changed and replacements < 2:
            continue
        effect = (leader_changed, replacements)
        if best is None or effect > best_effect:
            best_effect = effect
            best = Priority((a, b), (left, right))
    return best


@dataclass
class Alternative:
    patch: dict
    reasons: list[Violation]
    count: int
    position: int | None = None


def minutes(clock):
    hours, mins = map(int, clock.split(":"))
    return hours * 60 + mins


def relaxations(db, state, result, target=None):
    """Ищем ближайший порог по одному или двум условиям. Исключения не снимаем."""
    if target in result.ids:
        return improve_rank(db, state, result, target)
    if result.ids and not target:
        return []
    # Сначала сортируем пороги, затем проверяем только лучшие, включая ничьи.
    spans, candidates = {}, {}
    similar = state.get("similar")
    if similar and similar["cheaper_pct"]:
        max_rent = rank(db, dict(state, budget_usd=None)).profile.budget_usd
    else:
        max_rent = None
    for key in [target] if target else result.rows:
        reasons = tuple(result.rows[key].violations)
        if len(reasons) > 2 or reasons in candidates:
            continue
        if any(v.feature in ("excluded", "beach", "network") or v.side == "date" for v in reasons):
            continue
        if max_rent and any(v.feature == "rent" and v.actual > max_rent for v in reasons):
            continue
        patch, gap = {}, 0
        for feature, side, actual, limit in reasons:
            if feature == "work":
                patch["work"] = dict(state["work"], earliest_local=actual)
                gap += (minutes(limit) - minutes(actual)) / 1440
                continue
            if feature == "rent":
                column = f"rent_{result.profile.bedrooms}br"
                patch["budget_usd"] = actual
            else:
                column = feature
                bounds = patch.setdefault("bounds", [dict(b) for b in state["bounds"]])
                next(b for b in bounds if b["feature"] == feature)[side] = actual
            if column not in spans:
                values = [c[column] for c in db.values() if c[column] is not None]
                spans[column] = max(values) - min(values) or 1
            gap += abs(actual - limit) / spans[column]
        candidates[reasons] = ((len(reasons), gap), key, patch)

    found = []
    for reasons, (order, key, patch) in sorted(candidates.items(), key=lambda item: item[1][0]):
        if len(found) >= 3 and order != found[-1][0]:
            break
        ids = rank(db, {**state, **patch}).ids
        if key in ids:
            position = ids.index(key) + 1 if target else None
            found.append((order, Alternative(patch, list(reasons), len(ids), position)))
    found.sort(key=lambda item: (item[0], -item[1].count))
    return [alt for _, alt in found[:3]]


def improve_rank(db, state, result, target):
    """Как высоко можно поднять город, изменив вес одного предпочтения?"""
    best = result.ids.index(target) + 1
    if best == 1 or result.rows[target].score is None:
        return []
    answer = []
    prefs = state.get("preferences", [])
    for i, pref in enumerate(prefs):
        original = pref.get("weight", 2)
        for weight in sorted((1, 2, 3), key=lambda k: abs(k - original)):
            if weight == original:
                continue
            changed = prefs.copy()
            changed[i] = dict(pref, weight=weight)
            ids = rank(db, dict(state, preferences=changed)).ids
            position = ids.index(target) + 1
            if position < best:
                best = position
                reason = Violation(pref["feature"], "weight", weight, original)
                answer = [Alternative({"preferences": changed}, [reason], len(ids), position)]
    return answer


def tradeoffs(db, state, result, more):
    """Меняем ровно одно условие, остальное, в том числе исключения, сохраняем."""
    if more:
        cap = result.profile.budget_usd
        if not cap:
            return []
        pool = rank(db, dict(state, budget_usd=None))
        prices = sorted(pool.rows[k].rent for k in pool.ids if pool.rows[k].rent > cap)
        if len(prices) < more:
            return []
        value = prices[more - 1]
        ids = rank(db, dict(state, budget_usd=value)).ids
        reason = Violation("rent", "upper", value, cap)
        return [Alternative({"budget_usd": value}, [reason], len(ids))]

    filters = {
        name: {key: None}
        for key, name in [("budget_usd", "rent"), ("work", "work"), ("beach", "beach")]
        if state.get(key)
    }
    bounds = state.get("bounds", [])
    for rule in bounds:
        filters[rule["feature"]] = {"bounds": [b for b in bounds if b != rule]}
    effects = []
    for name, patch in filters.items():
        count = len(rank(db, {**state, **patch}).ids)
        if count > len(result.ids):
            effects.append(Alternative(patch, [Violation(name, "remove")], count))
    return sorted(effects, key=lambda a: -a.count)[:3]
