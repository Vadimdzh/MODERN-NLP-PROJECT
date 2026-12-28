"""Парные результаты версии до и после добавления уточнений. Работает без сети."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from core.catalog import load_catalog
from . import adaptive, paired, replay, report

RESULTS = Path(__file__).parent / "results"
ARCHIVE = RESULTS / "adaptive-logs.zip"
FIXED = RESULTS / "final108-logs.zip"


def observations(path=ARCHIVE):
    rows = report.pairs(path, run="main")
    plan = paired.panel() + [(name, lang) for name in adaptive.tasks() for lang in ("ru", "en")]
    for i, ((a, b), task) in enumerate(zip(rows, plan, strict=True), 1):
        if (a["case"], a["lang"]) != task or a["pair"] != i or b["pair"] != i:
            raise ValueError(f"Different panel at row {i}")
    return rows


def focus_pairs(rows, path=ARCHIVE):
    """Сравниваем два запуска нового агента, сохраняя исходные 108 пар."""
    main = {(r["case"], r["lang"]): r for _, r in rows}
    with ZipFile(path) as archive:
        fresh = map(json.loads, archive.read("focus/results.jsonl").splitlines())
        return [
            (dict(main[r["case"], r["lang"]], version="main"), dict(r, version="final"))
            for r in fresh
        ]


def verify(rows, focused):
    """Сравниваем входы модели и действия на записанных ответах. Нужны веса E5."""
    db = load_catalog()
    tasks = paired.cases() | adaptive.tasks()
    with ZipFile(ARCHIVE) as archive:
        hashes = json.loads(archive.read("verification/requests.json"))
    changed = set()
    with TemporaryDirectory() as tmp, paired.previous.archived(db, FIXED, FIXED, "run1") as agent:
        meter = paired.Meter(Path(tmp) / "offline.txt", 1000)
        for stage, group in [("main", rows), ("focus", focused)]:
            for _, r in group:
                task = r["case"] + "." + r["lang"]
                result = replay.replay(r, tasks[r["case"]], db, meter, old=agent)
                same = result["request_hash"] == hashes[stage][task]
                if same and all(result[k] == r[k] for k in ("steps", "calls", "ok", "failure")):
                    continue
                if stage == "focus" or task not in hashes["focus"]:
                    raise ValueError(f"Unverified result: {stage}/{task}")
                changed.add(task)
    print("Identical original traces", len(rows) - len(changed), "of", len(rows))
    print("Different traces", sorted(changed), "verified follow-ups", len(focused))


def summary(rows):
    for title, part in [("Original", rows[:80]), ("New tasks", rows[80:])]:
        print(title, report.scores(part), "95% delta pp", (report.interval(part) * 100).round(2))
        valid = [
            (a, b)
            for a, b in part
            if {a["failure"], b["failure"]}.isdisjoint(report.SERVICE_ERRORS)
        ]
        if len(valid) < len(part):
            print(
                "No API errors",
                report.scores(valid),
                "95% delta pp",
                (report.interval(valid) * 100).round(2),
            )
        for lang in ["ru", "en"]:
            print(lang, report.scores([(a, b) for a, b in part if a["lang"] == lang]))
        for version in zip(*part):
            ms = [r["ms"] for r in version]
            print(
                version[0]["version"],
                "calls",
                sum(r["calls"] for r in version),
                "tokens",
                sum(r["tokens"] for r in version),
                "median/p95 ms",
                median(ms),
                round(np.percentile(ms, 95)),
            )
        for a, b in part:
            if not (a["ok"] and b["ok"]):
                print(a["case"], a["lang"], a["failure"] or "ok", "->", b["failure"] or "ok")
    for label, names in [
        ("Disambiguation", ("A1", "A2", "A3", "A4")),
        ("Precise requests", ("A5", "A6")),
        ("Stability", ("R1", "R2")),
        ("Verified changes", ("F1", "F2", "F3", "F4")),
        ("Preview", ("F5", "F6")),
    ]:
        print(label, report.scores([(a, b) for a, b in rows[80:] if a["case"] in names]))
    db, tasks = load_catalog(), paired.cases()
    for col in zip(*rows[:80]):
        prices = Counter(report.budget_status(r, tasks[r["case"]]["expected"], db) for r in col)
        print(col[0]["version"], report.checks(col, tasks), "over budget", prices["over_budget"])


def export(rows, path):
    db = load_catalog()
    tasks = paired.cases() | adaptive.tasks()
    initial = json.loads((paired.ROOT / "examples/acceptance.json").read_bytes())[0]["args"][
        "patch"
    ]
    items = []
    for a, b in rows:
        task = tasks[a["case"]]
        seed = initial if a["case"] == "L2" else task.get("seed", {})
        data = dict(
            pair=a["pair"],
            case=a["case"],
            lang=a["lang"],
            query=task[a["lang"]],
            initial_profile=json.dumps(seed, ensure_ascii=False),
            expected=json.dumps(task["expected"], ensure_ascii=False),
        )
        for r in (a, b):
            s = r["steps"][-1] if r["steps"] else {}
            prefix = r["version"] + "_"
            for k in ("ok", "failure", "calls", "tokens", "ms"):
                data[prefix + k] = r[k]
            data[prefix + "actions"] = " | ".join(" ".join(t["trace"]) for t in r["steps"])
            data[prefix + "question"] = (
                s.get("meaning") or s.get("topic") or ("priority" if s.get("priority") else "")
            )
            ids = (
                s.get("ids", [])[:3]
                if s.get("action") in ("search", "similar")
                else s.get("focus", [])
            )
            data[prefix + "cities"] = (
                " | ".join(db[k]["label"] for k in ids)
                if r["failure"] not in report.NO_RESULT
                else ""
            )
            data[prefix + "robust"] = db[s["robust"]]["label"] if s.get("robust") else ""
            data[prefix + "hits"] = s.get("hits", {}).get(s.get("robust"), "")
            data[prefix + "variants"] = s.get("total", 0)
            data[prefix + "changes"] = json.dumps(s.get("alternatives", []), ensure_ascii=False)
            data[prefix + "counts_after_changes"] = json.dumps(s.get("counts", []))
            data[prefix + "preview"] = s.get("preview", "")
            data[prefix + "unverified"] = " | ".join(s.get("unverified", []))
            data[prefix + "profile"] = json.dumps(s.get("profile"), ensure_ascii=False)
        items.append(data)
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=items[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--focus-csv", type=Path)
    parser.add_argument(
        "--verify", action="store_true", help="Replay recorded calls locally with E5"
    )
    args = parser.parse_args()
    pairs = observations()
    summary(pairs)
    focused = focus_pairs(pairs)
    print("New agent before/after final fixes (selected tasks only)", report.scores(focused))
    with ZipFile(ARCHIVE) as archive:
        for stage in ("pilot", "check", "main", "focus"):
            runs = list(map(json.loads, archive.read(f"{stage}/results.jsonl").splitlines()))
            print(
                stage,
                "calls",
                sum(r["calls"] for r in runs),
                "tokens",
                sum(r["tokens"] for r in runs),
            )
    if args.csv:
        export(pairs, args.csv)
    if args.focus_csv:
        export(focused, args.focus_csv)
    if args.verify:
        verify(pairs, focused)
