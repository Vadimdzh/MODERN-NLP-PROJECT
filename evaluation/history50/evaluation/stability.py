"""Сверка двух живых прогонов с сохранённой оценкой. Ключ и сеть не нужны."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from core.catalog import load_catalog
from . import paired, report

RESULTS = Path(__file__).parent / "results"
ARCHIVE = RESULTS / "stability-logs.zip"


def observations():
    """Одна строка на сценарий в исходном порядке, даже если агент ошибся."""
    with (RESULTS / "replay.csv").open(encoding="utf-8-sig", newline="") as src:
        reference = [dict(r, ok=int(r["replay_ok"])) for r in csv.DictReader(src)]
    tasks = paired.cases()
    with ZipFile(ARCHIVE) as archive:
        runs = [archive.read(f"run{i}/results.jsonl").splitlines() for i in (1, 2)]
    rows = list(zip(reference, *[map(json.loads, run) for run in runs], strict=True))
    for i, ((name, lang), triple) in enumerate(zip(paired.panel(), rows, strict=True), 1):
        if any((int(r["pair"]), r["case"], r["lang"]) != (i, name, lang) for r in triple):
            raise ValueError(f"Different scenarios at position {i}")
        if triple[0]["query"] != tasks[name][lang]:
            raise ValueError(f"Different text at position {i}")
    return rows


def top3(row):
    """После вопроса у агента может остаться список от предыдущего хода."""
    step = row["steps"][-1] if row["steps"] else {}
    if step.get("action") in ("search", "similar") and row["failure"] not in report.NO_RESULT:
        return step["ids"][:3]
    return []


def summarize(rows):
    tasks, db = paired.cases(), load_catalog()
    reference, first, second = zip(*rows)
    print("Replay", sum(r["ok"] for r in reference), "/", len(rows))
    for index, run in enumerate((first, second), 1):
        compared = report.scores(list(zip(reference, run)))
        print(
            f"Run {index}",
            compared["current"],
            "gained",
            compared["improved"],
            "lost",
            compared["worse"],
        )
        print("Passed by language", dict(Counter(r["lang"] for r in run if r["ok"])))
        print("Checks", dict(report.checks(run, tasks)))
        prices = Counter(report.budget_status(r, tasks[r["case"]]["expected"], db) for r in run)
        prices.pop("", None)
        print("Rent", dict(prices))
        print("Calls", sum(r["calls"] for r in run), "tokens", sum(r["tokens"] for r in run))
        print("Median and p95 (ms)", np.percentile([r["ms"] for r in run], [50, 95]))
    outcomes = Counter((a["ok"], b["ok"]) for _, a, b in rows)
    passed = sum(r["ok"] for r in first + second)
    total = 2 * len(rows)
    print("Live", passed, "/", total, f"({passed / total:.1%})")
    print("Same outcome", outcomes[1, 1] + outcomes[0, 0], "/", len(rows))
    print(
        "Both passed",
        outcomes[1, 1],
        "only first",
        outcomes[1, 0],
        "only second",
        outcomes[0, 1],
        "neither",
        outcomes[0, 0],
    )
    # Группировка по задаче сохраняет оба повтора и оба языка в одной выборке.
    comparisons = [(ref, r) for ref, a, b in rows for r in (a, b)]
    delta = np.mean([r["ok"] - ref["ok"] for ref, r in comparisons])
    print(
        "Mean live minus replay (pp)",
        round(delta * 100, 2),
        "95% bootstrap",
        (100 * report.interval(comparisons)).round(2),
    )
    rankings = [(top3(a), top3(b)) for _, a, b in rows]
    lists = [(a, b) for a, b in rankings if a and b]
    print(
        "Nonempty in both",
        len(lists),
        "same first",
        sum(a[0] == b[0] for a, b in lists),
        "same up to three",
        sum(a == b for a, b in lists),
    )
    for ref, a, b in rows:
        if not (ref["ok"] and a["ok"] and b["ok"]):
            print(
                f'{ref["case"]}.{ref["lang"]}',
                ref["replay_failure"] or "ok",
                a["failure"] or "ok",
                b["failure"] or "ok",
            )


def export(rows, path):
    tasks, db = paired.cases(), load_catalog()
    records = []
    for ref, first, second in rows:
        data = {k: ref[k] for k in ("pair", "case", "lang", "query", "replay_ok", "replay_failure")}
        expected = tasks[ref["case"]]["expected"]
        data["expected"] = json.dumps(expected, ensure_ascii=False)
        for prefix, r in (("run1_", first), ("run2_", second)):
            step = r["steps"][-1] if r["steps"] else {}
            cities = top3(r)
            if step.get("action") in ("compare", "why_city"):
                cities = step["focus"]
            for key in ("ok", "failure", "calls", "tokens", "ms"):
                data[prefix + key] = r[key]
            data[prefix + "actions"] = " | ".join(" ".join(s["trace"]) for s in r["steps"])
            data[prefix + "topics"] = " | ".join(s["topic"] or "none" for s in r["steps"])
            data[prefix + "cities"] = " | ".join(db[k]["label"] for k in cities)
            data[prefix + "budget"] = report.budget_status(r, expected, db)
            data[prefix + "profile"] = json.dumps(step.get("profile"), ensure_ascii=False)
        records.append(data)
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = observations()
    summarize(rows)
    if args.csv:
        export(rows, args.csv)
