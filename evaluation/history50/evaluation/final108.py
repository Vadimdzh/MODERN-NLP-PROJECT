"""Полные запуски итоговой сборки против 108 диалогов до исправлений. Без API."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from core.catalog import load_catalog
from . import adaptive, comparison, paired, replay, report
from .stability import top3

ARCHIVE = comparison.FIXED
LABELS = ("before", "run1", "run2")


def runs(path):
    with ZipFile(path) as archive:
        return [
            list(map(json.loads, archive.read(f"run{i}/results.jsonl").splitlines()))
            for i in (1, 2)
        ]


def align(*columns):
    rows = list(zip(*columns, strict=True))
    for group in rows:
        if len({(r["pair"], r["case"], r["lang"]) for r in group}) != 1:
            raise ValueError("All runs must have the same inputs in the same order")
    return rows


def observations():
    """В основной паре берём только нового агента до двух исправлений."""
    before = [b for _, b in comparison.observations()]
    return align(before, *runs(ARCHIVE))


def outcomes(rows):
    return Counter((a["ok"], b["ok"]) for *_, a, b in rows)


def rankings(rows):
    results = [(top3(a), top3(b)) for *_, a, b in rows]
    valid = [(a, b) for a, b in results if a and b]
    return dict(
        nonempty=len(valid),
        leader=sum(a[0] == b[0] for a, b in valid),
        top3=sum(a == b for a, b in valid),
    )


def summary(rows):
    for name, part in [("All", rows), ("Original", rows[:80]), ("Additional", rows[80:])]:
        print(name, len(part), "outcomes", outcomes(part), "rankings", rankings(part))
        before, first, second = zip(*part)
        for label, run in zip(LABELS[1:], (first, second)):
            print(label, report.scores(list(zip(before, run))))
        pairs = [(old, r) for old, a, b in part for r in (a, b)]
        delta = np.mean([r["ok"] - old["ok"] for old, r in pairs])
        print("Both runs combined", sum(r["ok"] for _, r in pairs), "of", len(pairs))
        print(
            "Mean difference in pp",
            round(100 * delta, 2),
            "95% interval",
            (100 * report.interval(pairs)).round(2),
        )

    print("Before / first / second", Counter(tuple(r["ok"] for r in group) for group in rows))
    for group in (
        ("A1", "A2", "A3", "A4"),
        ("A5", "A6"),
        ("R1", "R2"),
        ("F1", "F2", "F3", "F4"),
        ("F5", "F6"),
    ):
        part = [triple for triple in rows if triple[0]["case"] in group]
        print(group, [sum(r["ok"] for r in run) for run in zip(*part)], "of", len(part))
    db, tasks = load_catalog(), paired.cases()
    for label, run in zip(LABELS, zip(*rows)):
        print(label, "passed by language", Counter(r["lang"] for r in run if r["ok"]))
        print("Original checks", dict(report.checks(run[:80], tasks)))
        prices = Counter(
            report.budget_status(r, tasks[r["case"]]["expected"], db) for r in run[:80]
        )
        print(
            "Over budget",
            prices["over_budget"],
            "service errors",
            sum(r["failure"] in report.SERVICE_ERRORS for r in run),
        )
        print(
            "Calls",
            sum(r["calls"] for r in run),
            "tokens",
            sum(r["tokens"] for r in run),
            "median and p95 ms",
            np.percentile([r["ms"] for r in run], [50, 95]),
        )
    for triple in rows:
        ref = triple[0]
        if not all(r["ok"] for r in triple):
            print(ref["case"] + "." + ref["lang"], *(r["failure"] or "ok" for r in triple))


def export(rows, path, labels=LABELS):
    db = load_catalog()
    tasks = paired.cases() | adaptive.tasks()
    t01 = json.loads((paired.ROOT / "examples/acceptance.json").read_bytes())[0]["args"]["patch"]
    items = []
    for group in rows:
        ref = group[0]
        task = tasks[ref["case"]]
        data = {k: ref[k] for k in ("pair", "case", "lang")}
        data["query"] = task[ref["lang"]]
        for field in ("ok", "failure", "calls", "tokens", "ms"):
            for label, row in zip(labels, group, strict=True):
                data[f"{label}_{field}"] = row[field]
        seed = t01 if ref["case"] == "L2" else task.get("seed", {})
        data["initial_profile"] = json.dumps(seed, ensure_ascii=False)
        data["expected"] = json.dumps(task["expected"], ensure_ascii=False)
        for label, row in zip(labels, group, strict=True):
            step = row["steps"][-1] if row["steps"] else {}
            data[label + "_actions"] = " | ".join(" ".join(s["trace"]) for s in row["steps"])
            data[label + "_question"] = (
                step.get("meaning")
                or step.get("topic")
                or ("priority" if step.get("priority") else "")
            )
            data[label + "_top3"] = " | ".join(db[k]["label"] for k in top3(row))
            data[label + "_changes"] = json.dumps(step.get("alternatives", []), ensure_ascii=False)
            data[label + "_profile"] = json.dumps(step.get("profile"), ensure_ascii=False)
        items.append(data)
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=items[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def verify(rows, archive=ARCHIVE):
    """Проверка состояний на сохранённых вызовах инструментов. Требуются веса E5."""
    db = load_catalog()
    tasks = paired.cases() | adaptive.tasks()
    with TemporaryDirectory() as tmp, paired.previous.archived(
        db, archive, archive, "run1"
    ) as agent:
        meter = paired.Meter(Path(tmp) / "offline.txt", 1000)
        checked = 0
        for *_, first, second in rows:
            for r in (first, second):
                if r["failure"] in report.SERVICE_ERRORS:
                    continue
                actual = replay.replay(r, tasks[r["case"]], db, meter, old=agent)
                if any(actual[k] != r[k] for k in ("steps", "calls", "ok", "failure")):
                    raise ValueError(f"Different trace: {r['case']}.{r['lang']}")
                checked += 1
        print("Verified traces", checked, "of", 2 * len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--verify", action="store_true", help="Replay locally with E5")
    args = parser.parse_args()
    rows = observations()
    summary(rows)
    if args.csv:
        export(rows, args.csv)
    if args.verify:
        verify(rows)
