"""Сводка парных результатов. Читает журнал без повторных вызовов DeepSeek."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np

from core.catalog import load_catalog
from .dialogs import expected_ids
from .paired import cases

CHANGED = {"S2", "D2", "L1", "L2", "L3", "L4", "L5"}
CYCLING = {"S2", "D2", "L1", "L2", "L3", "L4", "V7", "X2"}
SERVICE_ERRORS = {"api", "network", "rate", "key"}
NO_RESULT = SERVICE_ERRORS | {"invalid", "limit"}


def group(name):
    if name.startswith("X"):
        return "challenge"
    return "changed" if name in CHANGED else "same"


def pairs(path=None, *, run="primary"):
    path = path or Path(__file__).parent / "results/deepseek-logs.zip"
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            data = archive.read(f"{run}/results.jsonl").decode("utf-8")
    else:
        data = path.read_text(encoding="utf-8")
    grouped = defaultdict(dict)
    for line in data.splitlines():
        r = json.loads(line)
        pair = grouped[r["pair"]]
        if r["version"] in pair:
            raise ValueError("Duplicate observation")
        pair[r["version"]] = r
    rows = []
    for i, p in grouped.items():
        if len(p) != 2 or any(r["failure"] == "limit" for r in p.values()):
            print(f"Pair {i} is incomplete")
            continue
        a, b = p["previous"], p["current"]
        if (a["case"], a["lang"]) != (b["case"], b["lang"]):
            raise ValueError("Compared different inputs")
        rows.append((a, b))
    return rows


def interval(rows):
    # Две языковые версии одной задачи попадают в выборку вместе.
    groups = defaultdict(list)
    for old, new in rows:
        groups[old["case"]].append(new["ok"] - old["ok"])
    units = np.array([(sum(d), len(d)) for d in groups.values()])
    ids = np.random.default_rng(42).integers(len(units), size=(10000, len(units)))
    deltas, counts = units[ids].sum(axis=1).T
    return np.quantile(deltas / counts, [0.025, 0.975])


def scores(rows):
    previous = sum(a["ok"] for a, _ in rows)
    current = sum(b["ok"] for _, b in rows)
    improved = sum(a["ok"] < b["ok"] for a, b in rows)
    worse = sum(a["ok"] > b["ok"] for a, b in rows)
    return dict(n=len(rows), previous=previous, current=current, improved=improved, worse=worse)


def budget_status(r, expected, db):
    """Проверяем фактическую аренду по запросу, даже если агент потерял бюджет."""
    if "cap" not in expected:
        return ""
    step = r["steps"][-1] if r["steps"] else {}
    if step.get("action") not in ("search", "similar") or r["failure"] in NO_RESULT:
        return "no_search"
    if not step["ids"]:
        return "empty"
    col = f"rent_{expected['beds']}br"
    if any(db[key][col] > expected["cap"] for key in step["ids"]):
        return "over_budget"
    return "within_budget"


def checks(version, tasks):
    """Срезы для трёх исправлений. Вопрос после выдачи не блокирует подбор."""
    counts = Counter({"blocking questions": 0, "invalid": 0})
    for row in version:
        e = tasks[row["case"]]["expected"]
        if "cap" in e:
            counts["rent"] += row["ok"]
        if "ask" in e or "first_ask" in e:
            counts["required clarification"] += row["ok"]
        if row["case"] in CYCLING:
            counts["cycling"] += row["ok"]
        if row["steps"] and row["steps"][-1]["action"] == "ask" and "ask" not in e:
            counts["blocking questions"] += 1
        if row["failure"] == "invalid":
            counts["invalid"] += 1
    return counts


def print_report(rows):
    if not rows:
        raise ValueError("No complete pairs")
    print("All", scores(rows))
    print("Delta 95% interval, percentage points", (100 * interval(rows)).round(2))
    for label in ("same", "changed", "challenge", "ru", "en"):
        subset = [(a, b) for a, b in rows if label in (a["lang"], group(a["case"]))]
        print(label, scores(subset))
    available = [(a, b) for a, b in rows if {a["failure"], b["failure"]}.isdisjoint(SERVICE_ERRORS)]
    print("Both services available", scores(available))
    print("Both made API calls", scores([(a, b) for a, b in rows if a["calls"] and b["calls"]]))
    db, tasks = load_catalog(), cases()
    for i in [0, 1]:
        version = [r[i] for r in rows]
        ms = [r["ms"] for r in version]
        budgets = Counter(budget_status(r, tasks[r["case"]]["expected"], db) for r in version)
        budgets.pop("", None)
        print(version[0]["version"], "checks", dict(checks(version, tasks)))
        print(version[0]["version"], "rent limits", dict(budgets))
        print(
            version[0]["version"],
            "calls",
            sum(r["calls"] for r in version),
            "tokens",
            sum(r["tokens"] for r in version),
            "median ms",
            median(ms),
            "p95 ms",
            round(float(np.percentile(ms, 95))),
            "without API",
            sum(r["calls"] == 0 for r in version),
        )
    for a, b in rows:
        if not (a["ok"] and b["ok"]):
            print(a["case"], a["lang"], a["failure"] or "ok", "->", b["failure"] or "ok")


def export(rows, path):
    db, tasks = load_catalog(), cases()
    records = []
    for a, b in rows:
        name, lang = a["case"], a["lang"]
        case = tasks[name]
        expected = case["expected"]
        target = expected_ids(db, expected)[:3] if "sort" in expected or "near" in expected else []
        data = dict(
            pair=a["pair"],
            case=name,
            lang=lang,
            group=group(name),
            query=case[lang],
            expected=json.dumps(expected, ensure_ascii=False),
            expected_top3=" | ".join(db[k]["label"] for k in target),
        )
        for r in (a, b):
            s = r["steps"][-1] if r["steps"] else {}
            ids = []
            if s.get("action") in ("search", "similar"):
                ids = s["ids"][:3]
            if s.get("action") in ("compare", "why_city"):
                ids = s["focus"]
            if r["failure"] in NO_RESULT:
                ids = []
            prefix = r["version"] + "_"
            for key in ["ok", "failure", "calls", "tokens", "ms"]:
                data[prefix + key] = r[key]
            data[prefix + "actions"] = " | ".join(" ".join(t["trace"]) for t in r["steps"])
            data[prefix + "topic"] = s.get("topic")
            data[prefix + "question"] = s.get("question")
            data[prefix + "budget"] = budget_status(r, expected, db)
            data[prefix + "cities"] = " | ".join(db[k]["label"] for k in ids)
            data[prefix + "components"] = " | ".join(s.get("components", [])) if ids else ""
            data[prefix + "profile"] = json.dumps(s.get("profile"), ensure_ascii=False)
            data[prefix + "unverified"] = " | ".join(s.get("unverified", []))
        records.append(data)
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "journal", type=Path, nargs="?", help="JSONL or ZIP. Default: first comparison"
    )
    parser.add_argument("--run", choices=["primary", "repeats", "check"], default="primary")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = pairs(args.journal, run=args.run)
    print_report(rows)
    if args.csv:
        export(rows, args.csv)
