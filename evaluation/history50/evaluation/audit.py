"""Дополнительные проверки по сохранённым ответам. Никаких обращений к API."""

import argparse
import json
from math import floor
from pathlib import Path

from core.agent import Agent
from core.catalog import load_catalog
from core.ranking import update
from core.tools import validate_call
from .dialogs import assess, snapshot
from .paired import cases
from .report import pairs

GENERAL_BIKE = {"S2", "D2", "L1", "L2", "L3"}


def accepts_commuting(row, expected, db):
    """Что если для общего запроса о велосипеде засчитывать и прежний показатель?"""
    if row["ok"] or row["case"] not in GENERAL_BIKE or not row["steps"]:
        return row["ok"]
    if row["failure"] not in ("top3", "components", "unverified"):
        return 0
    alternative = dict(expected)
    if "sort" in expected:
        alternative["sort"] = "+bike_pct"
    else:
        alternative["features"] = [
            "bike_pct" if f == "bike_network" else f for f in expected["features"]
        ]
    return int(not assess(db, row["steps"][-1], alternative))


def rent_calls(row):
    """Найдём вызовы, где модель включила аренду в список общих ограничений."""
    for request in row["requests"]:
        for tool in request.get("tools", []):
            try:
                payload = json.loads(tool["arguments"])
            except (TypeError, ValueError):
                continue
            if not isinstance(payload, dict) or not isinstance(payload.get("patch"), dict):
                continue
            bounds = payload["patch"].get("bounds")
            if isinstance(bounds, list) and any(
                isinstance(b, dict) and b.get("feature") == "rent" for b in bounds
            ):
                yield request, tool["name"], payload


def recalculate(row, case, db):
    """Пересчитываем только выдачу по первому search последней реплики."""
    turn = len(case[row["lang"]].split("|"))
    first = next((q for q in row["requests"] if q["turn"] == turn), None)
    request, name, args = next(rent_calls(row))
    if first is not request or name != "search" or len(request["tools"]) != 1:
        return None
    patch = args["patch"]
    bounds = patch.pop("bounds")
    rent = [b for b in bounds if b["feature"] == "rent"]
    if len(rent) != 1 or rent[0].get("lower") is not None or rent[0].get("upper") is None:
        return None
    cap = floor(rent[0]["upper"])
    patch["budget_usd"] = min(patch.get("budget_usd") or cap, cap)
    bounds.remove(rent[0])
    if bounds:
        patch["bounds"] = bounds
    tool = validate_call(name, args, db)
    prior = row["steps"][turn - 2]["saved"] if turn > 1 else {}
    agent = Agent(db, prior)
    agent.trace = [name]
    agent.store(update(prior, tool), tool.preview)
    agent.unverified = tool.unverified
    agent.refresh()
    return assess(db, snapshot(agent), case["expected"]) or "ok"


def audit(rows):
    db, tasks = load_catalog(), cases()
    for version in zip(*rows):
        flexible = sum(accepts_commuting(r, tasks[r["case"]]["expected"], db) for r in version)
        affected = [(r, len(list(rent_calls(r)))) for r in version]
        affected = [(r, n) for r, n in affected if n]
        print(version[0]["version"], "alternative cycling metric", flexible, "/", len(version))
        print("rent in bounds:", sum(n for _, n in affected), "calls in", len(affected), "dialogs")
        if version[0]["version"] == "current":
            for r, _ in affected:
                result = recalculate(r, tasks[r["case"]], db)
                print(r["case"], r["lang"], r["failure"] or "ok", "->", result or "not replayed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path, nargs="?", help="Default: archived primary run")
    audit(pairs(parser.parse_args().journal))
