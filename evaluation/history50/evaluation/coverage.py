"""Два запуска до и после проверки полноты запроса. Расчёт без доступа к API."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from core.catalog import load_catalog
from . import comparison, drafts, final108, paired, report

ARCHIVE = comparison.RESULTS / "coverage-logs.zip"
LABELS = ("old1", "old2", "new1", "new2")


def observations():
    return final108.align(*final108.runs(final108.ARCHIVE), *final108.runs(ARCHIVE))


def compare(title, pairs):
    score = report.scores(pairs)
    delta = (score["current"] - score["previous"]) * 100 / len(pairs)
    print(
        title,
        score,
        "mean change pp",
        round(delta, 2),
        "95% CI",
        (report.interval(pairs) * 100).round(2),
    )


def summary(rows):
    tasks, db = paired.cases(), load_catalog()
    others = [g for g in rows if g[0]["lang"] != "en" or g[0]["case"] not in ("L2", "L5")]
    for title, part in [
        ("All", rows),
        ("Original", rows[:80]),
        ("Additional", rows[80:]),
        ("Except L2.en and L5.en", others),
    ]:
        # Оба языка и повтора одной задачи остаются в одном блоке при бутстрэпе.
        pairs = [(old, new) for a, b, c, d in part for old, new in [(a, c), (b, d)]]
        compare(f"{title} {len(part)}", pairs)
        served = [
            (a, b)
            for a, b in pairs
            if {a["failure"], b["failure"]}.isdisjoint(report.SERVICE_ERRORS)
        ]
        if 0 < len(served) < len(pairs):
            compare("Without API errors", served)

    for label, group in (("Old", [row[:2] for row in rows]), ("New", [row[2:] for row in rows])):
        print(label, "outcomes", final108.outcomes(group), "rankings", final108.rankings(group))
    for label, run in zip(LABELS, zip(*rows)):
        print(
            label,
            "passed",
            sum(r["ok"] for r in run),
            "original",
            sum(r["ok"] for r in run[:80]),
            "additional",
            sum(r["ok"] for r in run[80:]),
            "by language",
            Counter(r["lang"] for r in run if r["ok"]),
        )
        print(
            "Calls",
            sum(r["calls"] for r in run),
            "tokens",
            sum(r["tokens"] for r in run),
            "median/p95 ms",
            np.percentile([r["ms"] for r in run], [50, 95]),
        )
        prices = Counter(
            report.budget_status(r, tasks[r["case"]]["expected"], db) for r in run[:80]
        )
        print(
            "Over budget",
            prices["over_budget"],
            "service errors",
            sum(r["failure"] in report.SERVICE_ERRORS for r in run),
        )
    for group in rows:
        if not all(r["ok"] for r in group) or group[0]["case"] in {"L2", "L5"}:
            print(group[0]["case"] + "." + group[0]["lang"], *(r["failure"] or "ok" for r in group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--verify", action="store_true", help="Replay locally with E5")
    args = parser.parse_args()
    rows = observations()
    summary(rows)
    if args.csv:
        final108.export(rows, args.csv, LABELS)
    if args.verify:
        drafts.summary(list(drafts.audit(ARCHIVE)))
