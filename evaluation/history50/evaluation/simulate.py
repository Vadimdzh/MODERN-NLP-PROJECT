"""Independent preference simulator for a one-question policy comparison. No network."""

import csv
from math import log2
from random import Random
from statistics import mean
import numpy as np
from core.catalog import ROOT, load_catalog
from core.decisions import prefer, priority_question
from core.ranking import rank

CRITERIA = dict(
    rent="min",
    jan_f="max",
    hot_days="min",
    transit_pct="max",
    walk_pct="max",
    bike_pct="max",
    population="max",
)


def simulate(n=500, seed=42):
    rng = Random(seed)
    db = load_catalog()
    rows = []
    for i in range(n):
        beds = rng.choice([1, 2])
        cap = rng.choice([1400, 1600, 1800, 2200, 2600])
        hidden = rng.sample(list(CRITERIA), 4)
        features = [f for f in CRITERIA if f in hidden]
        state = dict(
            bedrooms=beds,
            budget_usd=cap,
            preferences=[dict(feature=f, direction=CRITERIA[f]) for f in features],
        )
        initial = rank(db, state)
        ids = initial.ids
        assert len(ids) >= 5
        # Hidden utility uses ranks within the feasible pool, unrelated to min-max scaling.
        # Ties get midranks. Quantile thresholds create a fixed graded relevance.
        percentiles = {}
        for f in hidden:
            col = f if f != "rent" else f"rent_{beds}br"
            vals = {k: db[k][col] * (1 if CRITERIA[f] == "max" else -1) for k in ids}
            percentiles[f] = {
                k: sum((v < vals[k]) + 0.5 * (v == vals[k]) for v in vals.values()) / len(ids)
                for k in ids
            }

        def utility(k):
            a, b, c, d = [percentiles[f][k] for f in hidden]
            return 0.48 * a + 0.25 * b + 0.13 * c + 0.06 * d + 0.08 * min(a, b)

        ideal = sorted(sorted(ids), key=utility, reverse=True)
        rel = {k: 3 if j == 0 else 2 if j < 3 else 1 if j < 5 else 0 for j, k in enumerate(ideal)}

        def dcg(top):
            return sum((2 ** rel[k] - 1) / log2(i + 2) for i, k in enumerate(top[:3]))

        question = priority_question(db, state)
        for policy, pair in [
            ("B", None),
            ("C", features[:2]),
            ("D", question.pair if question else None),
        ]:
            top = ids[:3]
            if pair:
                a, b = sorted(pair, key=hidden.index)
                profile = prefer(state, a, b)
                top = rank(db, profile).ids[:3]
            assert all(db[k][f"rent_{beds}br"] <= cap for k in top)
            rows.append(
                dict(
                    profile=i,
                    policy=policy,
                    cap=cap,
                    beds=beds,
                    priority=" ".join(hidden),
                    pair=" ".join(pair or []),
                    ideal=ideal[0],
                    top=" ".join(top),
                    hit=int(ideal[0] in top),
                    ndcg=dcg(top) / dcg(ideal),
                )
            )
    return rows


if __name__ == "__main__":
    rows = simulate()
    with (ROOT / "evaluation/results/simulation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    scores = {}
    for policy in "BCD":
        group = [r for r in rows if r["policy"] == policy]
        scores[policy] = np.array([r["ndcg"] for r in group])
        print(
            policy,
            "questions",
            sum(bool(r["pair"]) for r in group),
            "hit",
            mean(r["hit"] for r in group),
            "ndcg",
            scores[policy].mean(),
        )
    for baseline in "BC":
        delta = scores["D"] - scores[baseline]
        bootstrap = np.random.default_rng(42).choice(delta, (2000, len(delta))).mean(axis=1)
        print("D -", baseline, delta.mean(), np.quantile(bootstrap, [0.025, 0.975]))
