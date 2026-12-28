"""Проверка реальных диалогов. Каждый вызов, включая повтор, расходует бюджет API."""

import argparse
import csv
import json
import os
from datetime import datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo
from pathlib import Path
from time import perf_counter

from core.agent import Agent
from core.catalog import BEACHES, ROOT, load_catalog
from core.deepseek import DeepSeek, ServiceError
from core.semantic import ModelUnavailable

DIR = Path(__file__).parent
WORK = {"zone": "America/New_York", "start": "09:00", "earliest_local": "07:00"}


@lru_cache
def compatible_zone(zone):
    start = datetime(2027, 1, 1, 9, tzinfo=ZoneInfo("America/New_York"))
    return all((start + timedelta(days=i)).astimezone(ZoneInfo(zone)).hour >= 7 for i in range(365))


def expected_ids(db, expected):
    """Независимый расчёт по разметке задач. Не вызывает ранжирование приложения."""
    e = expected
    col = f"rent_{e.get('beds',1)}br"
    fields = {
        *e.get("features", []),
        e.get("sort", "")[1:],
        e.get("bike"),
        e.get("feature"),
        e.get("near"),
    }
    network = bool({"bike_network", "park_bike"} & fields)
    ids = [
        k
        for k, c in db.items()
        if c[col] <= e.get("cap", 10**9)
        and (
            "beach" not in e or (k in BEACHES and (e["beach"] == "any" or e["beach"] in BEACHES[k]))
        )
        and (not network or c["bike_network"] is not None)
        and (not e.get("work") or compatible_zone(c["tz"]))
        and c["population"] >= e.get("minpop", 0)
        and c["jan_f"] >= e.get("minjan", -100)
        and c["label"] not in (e.get("ref"), e.get("exclude"))
    ]
    if "near" in e:
        feature = e["near"]
        anchor = next(c[feature] for c in db.values() if c["label"] == e["ref"])
        values = {k: abs(db[k][feature] - anchor) for k in ids}
    elif "sort" in e:
        sign = -1 if e["sort"][0] == "+" else 1
        values = {k: sign * db[k][e["sort"][1:]] for k in ids}
    else:
        return ids
    return sorted(ids, key=lambda k: (values[k], db[k][col] if e.get("beds") else 0, k))


def snapshot(agent):
    """Фиксируем решение агента, чтобы его можно было проверить без повторного вызова API."""
    r = agent.result
    return dict(
        action=next(step for step in agent.trace if step != "resolve_city"),
        trace=agent.trace,
        topic=agent.clarification.topic if agent.clarification else None,
        question=agent.clarification.question if agent.clarification else None,
        priority=bool(agent.priority),
        focus=agent.focus,
        ids=r.ids,
        profile=r.profile.model_dump(exclude_none=True),
        saved=agent.profile,
        preview=agent.preview is not None,
        unverified=agent.unverified,
        components=list(r.rows[r.ids[0]].contributions) if r.ids else [],
        violations=[list(v) for key in agent.focus for v in r.rows[key].violations],
        alternatives=[a.patch for a in agent.alternatives],
    )


def assess(db, result, e):
    """Одинаковая проверка двух версий по фактической выдаче, без пересчёта рейтинга."""
    action = result["action"]
    ids, p = result["ids"], result["profile"]
    focus = [db[k]["label"] for k in result["focus"]]
    if "ask" in e:
        return "" if action == "ask" and result["topic"] == e["ask"] else "clarification"
    if "compare" in e:
        return "" if action == "compare" and sorted(focus) == sorted(e["compare"]) else "compare"
    if "why" in e:
        if action != "why_city" or focus != [e["why"]]:
            return "why"
        issues = result["violations"]
        return (
            "" if any(f == "rent" and v - bound == e["gap"] for f, _, v, bound in issues) else "gap"
        )
    if action != ("similar" if "ref" in e else "search"):
        return "intent"
    if result["preview"] != ("saved" in e):
        return "preview"
    if "saved" in e and result["saved"].get("budget_usd") != e["saved"]:
        return "saved_budget"
    if p.get("beach") != e.get("beach"):
        return "beach"
    if bool(result["unverified"]) != e.get("unverified", False):
        return "unverified"
    if p.get("work") != (WORK if e.get("work") else None):
        return "work"
    if p.get("bedrooms") != e.get("beds") or p.get("budget_usd") != e.get("cap"):
        return "rent_fields"
    correct = expected_ids(db, e)
    if set(ids) != set(correct):
        return "eligibility"
    if "interests" in e:
        if set(result["components"]) != set(e["interests"]) | set(e["features"]):
            return "components"
        if any(pref["direction"] != "max" for pref in p["preferences"]):
            return "direction"
    if "empty" in e:
        if not result["alternatives"] or result["alternatives"][0].get("budget_usd") != e["empty"]:
            return "relaxation"
    if ("near" in e or "sort" in e) and ids[:3] != correct[:3]:
        return "top3"
    return ""


def run_case(db, case, language, key, remaining):
    profile = {}
    if case["id"] == "L2":
        profile = json.loads((ROOT / "examples/acceptance.json").read_bytes())[0]["args"]["patch"]
    agent = Agent(db, profile)
    actions, used, tokens = [], 0, 0
    start = perf_counter()
    try:
        for message in case[language].split("|"):
            model = DeepSeek(key, max_calls=min(remaining - used, 4))
            try:
                agent.turn(message, model, language)
                actions.extend(agent.trace)
            finally:
                used += model.calls
                tokens += model.tokens
        error = assess(db, snapshot(agent), case["expected"])
    except ServiceError as exc:
        error = str(exc)
    except ModelUnavailable:
        error = "missing_e5"
    return dict(
        case=case["id"],
        lang=language,
        ok=int(not error),
        failure=error,
        actions=" ".join(actions),
        calls=used,
        tokens=tokens,
        ms=round(1000 * (perf_counter() - start)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid-limit", type=int, required=True)
    parser.add_argument("--suite", choices=["check", "cases"], default="check")
    parser.add_argument("--lang", choices=["ru", "en", "both"], default="both")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key or args.paid_limit < 1:
        parser.error("Set DEEPSEEK_API_KEY and a positive --paid-limit.")
    db = load_catalog()
    cases = json.loads((DIR / (args.suite + ".json")).read_bytes())
    languages = ["ru", "en"] if args.lang == "both" else [args.lang]
    remaining = args.paid_limit
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as out:
        writer = None
        for case in cases:
            for lang in languages:
                row = run_case(db, case, lang, key, remaining)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
                remaining -= row["calls"]
                print(row["case"], lang, row["failure"] or "OK", "remaining", remaining)
                if remaining <= 0 or row["failure"] in {"key", "api", "rate", "missing_e5"}:
                    return


if __name__ == "__main__":
    main()
