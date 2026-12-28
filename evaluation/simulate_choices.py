"""Один вопрос при известных скрытых предпочтениях. Без API и без обучения на ответах."""

import argparse
import csv
from collections import Counter, defaultdict
from itertools import product
from math import log2
from pathlib import Path
from statistics import mean

from core.catalog import load_catalog
from core.decisions import priority_question
from core.ranking import rank
from core.scenarios import BIKES, SHORES, explore

RENTS = [(1, 1400), (1, 1800), (2, 1700), (2, 2200), (1, 2600)]
GOALS = ["jan_f", "transit_pct", "walk_pct", "population", "hot_days"]
WEIGHTS = {"equal": (2, 2), "bike": (3, 1), "other": (1, 3)}


def quality(ids, ideal):
    """Релевантность 3, 2, 1 у первых трёх городов в точном профиле."""
    grades = dict(zip(ideal, (3, 2, 1)))

    def dcg(top):
        return sum((2 ** grades.get(k, 0) - 1) / log2(i + 2) for i, k in enumerate(top))

    return dcg(ids) / dcg(ideal)


def simulate():
    db = load_catalog()
    grid = product(RENTS, (None, "any", "ocean", "lake"), GOALS)
    for i, ((beds, cap), coast, goal) in enumerate(grid, 1):

        def profile(beach, bike, weight):
            a, b = WEIGHTS[weight]
            prefs = [
                dict(feature=bike, direction="max", weight=a),
                dict(feature=goal, direction="min" if goal == "hot_days" else "max", weight=b),
            ]
            return dict(bedrooms=beds, budget_usd=cap, beach=beach, preferences=prefs)

        start = (coast, "bike_network", "equal")
        state = profile(*start)
        base = rank(db, state).ids[:3]
        if len(base) < 2:
            continue
        old = "priority" if priority_question(db, state) else None
        study = explore(db, state)
        shores = SHORES if coast == "any" else (coast,)
        # Независимо от расчёта агента перебираем все возможные ответы пользователя.
        all_tops = {s: rank(db, profile(*s)).ids[:3] for s in product(shores, BIKES, WEIGHTS)}
        targets = {s: top for s, top in all_tops.items() if top}
        assert study.hits == Counter(k for top in targets.values() for k in top)
        for hidden, ideal in targets.items():
            row = dict(
                profile=i,
                beds=beds,
                cap=cap,
                coast=coast,
                goal=goal,
                beach=hidden[0],
                bike=hidden[1],
                weight=hidden[2],
                ideal=" ".join(ideal),
                leader_hit=int(base[0] in ideal),
                robust_hit=int(study.robust in ideal),
            )
            first = "beach" if coast == "any" else "cycling"
            for method, ask in [
                ("none", None),
                ("previous", old),
                ("first", first),
                ("adaptive", study.question),
            ]:
                # Политике доступен только один ответ. Все прочие поля остаются исходными.
                known = list(start)
                if ask:
                    j = ("beach", "cycling", "priority").index(ask)
                    known[j] = hidden[j]
                ids = all_tops[tuple(known)]
                row[method + "_ask"] = ask or ""
                row[method + "_hit"] = int(ideal[0] in ids)
                row[method + "_ndcg"] = round(quality(ids, ideal), 6)
            yield row


def summary(rows):
    profiles = defaultdict(list)
    for r in rows:
        profiles[r["profile"]].append(r)
    print("Profiles", len(profiles), "targets", len(rows))
    for method in ["none", "previous", "first", "adaptive"]:
        per_profile = [mean(r[method + "_hit"] for r in group) for group in profiles.values()]
        print(
            method,
            Counter(r[method + "_ask"] for r in rows),
            "hit",
            round(mean(r[method + "_hit"] for r in rows), 4),
            "ndcg",
            round(mean(r[method + "_ndcg"] for r in rows), 4),
            "hit averaged over profiles",
            round(mean(per_profile), 4),
        )
    print("First vs adaptive", Counter((r["first_hit"], r["adaptive_hit"]) for r in rows))
    print("Skipped questions by coast", Counter(r["coast"] for r in rows if not r["adaptive_ask"]))
    print(
        "Leader and robust in actual top 3",
        *(sum(r[k + "_hit"] for r in rows) for k in ("leader", "robust"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = list(simulate())
    summary(rows)
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
