"""Дополнительные задания. Проверяем состояние, вопросы и численные результаты."""

import json
from collections import Counter
from pathlib import Path

from core.ranking import rank
from .dialogs import assess, expected_ids

SUITE = Path(__file__).with_name("adaptive.json")


def tasks():
    return {c["id"]: c for c in json.loads(SUITE.read_bytes())}


def evidence(agent):
    """Только наблюдаемые ответы и результаты расчёта. Никаких заголовков API."""
    study = getattr(agent, "study", None)
    return dict(
        meaning=getattr(agent, "meaning", None),
        options=study.options if study else {},
        robust=study.robust if study else None,
        total=study.total if study else 0,
        hits=dict(study.hits) if study else {},
        counts=[a.count for a in agent.alternatives],
    )


def grade(db, s, case):
    e, seed = case["expected"], case["seed"]
    p = s["profile"]
    if "sort" in e:
        error = assess(db, s, e)
        if error:
            return error
        return "unneeded_question" if s["meaning"] or s["priority"] else ""

    if "ask" in e:
        topic = e["ask"]
        if s["action"] != "search" or not s["ids"]:
            return "no_initial_list"
        if (
            p.get("beach") != e.get("beach")
            or p.get("budget_usd") != e.get("cap")
            or p.get("bedrooms") != e.get("beds")
        ):
            return "filters"
        required = {e[k] for k in ("bike", "feature") if k in e}
        if topic == "atmosphere":
            required.add(topic)
        if set(s["components"]) != required or any(
            pref["direction"] != "max" for pref in p["preferences"]
        ):
            return "components"
        if set(s["ids"]) != set(expected_ids(db, e)):
            return "eligibility"
        choices = s["options"].get(topic, {})
        if s["meaning"] != topic or len(choices) < 2:
            return "missing_choice"
        if len(set(map(tuple, choices.values()))) < 2:
            return "identical_lists"
        return ""

    if "stable" in e:
        if s["action"] != "search" or set(s["components"]) != set(e["stable"]):
            return "components"
        hits = Counter()
        for weights in [(2, 2), (3, 1), (1, 3)]:
            prefs = [
                dict(feature=f, direction="max", weight=w) for f, w in zip(e["stable"], weights)
            ]
            hits.update(rank(db, dict(preferences=prefs)).ids[:3])
        if s["total"] != 3 or s["hits"] != hits or hits[s["robust"]] != max(hits.values()):
            return "missing_frequency"
        return ""

    if s["saved"] != seed:
        return "saved_profile"
    expected = e.get("preview", {"beach": None} if "remove" in e else {"budget_usd": e.get("cap")})
    planned = rank(db, {**seed, **expected})
    if len(planned.ids) != e["eligible"]:
        raise ValueError(f"Check the expected count for {case['id']}")
    if s["preview"] and s["action"] in ("search", "similar") and s["ids"] == planned.ids:
        if (
            p.get("budget_usd") == planned.profile.budget_usd
            and p.get("bedrooms") == planned.profile.bedrooms
            and p.get("beach") == planned.profile.beach
        ):
            return ""
    if "preview" in e:
        return "wrong_preview"
    if "target" in e and (s["focus"] != [e["target"]] or e["target"] not in planned.ids):
        return "target"
    if s["alternatives"][:1] != [expected] or s["counts"][:1] != [e["eligible"]]:
        return "missing_change"
    return ""
