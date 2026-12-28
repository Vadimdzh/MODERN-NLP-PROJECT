"""Проверка изменений в запросах к модели на двух сохранённых сериях. Без оплаты."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from core.catalog import load_catalog
from . import adaptive, final108, paired, previous, replay, report


def audit(archive=final108.ARCHIVE):
    """Если вход модели изменился, старый ответ не доказывает успех новой версии."""
    db = load_catalog()
    tasks = paired.cases() | adaptive.tasks()
    with TemporaryDirectory() as tmp, previous.archived(db, archive, archive, "run1") as old:
        meter = paired.Meter(Path(tmp) / "offline.txt", 2000)
        for group in final108.align(*final108.runs(archive)):
            entry = {k: group[0][k] for k in ("pair", "case", "lang")}
            task = tasks[entry["case"]]
            entry["query"] = task[entry["lang"]]
            for i, row in enumerate(group, 1):
                entry[f"old{i}_ok"] = row["ok"]
                entry[f"old{i}_failure"] = row["failure"]
                if row["failure"] in report.SERVICE_ERRORS:
                    entry[f"run{i}_same_requests"] = None
                    entry[f"run{i}_verified_ok"] = None
                    continue
                baseline = replay.replay(row, task, db, meter, old=old)
                current = replay.replay(row, task, db, meter, working=True)
                same = baseline["request_hash"] == current["request_hash"]
                for result in (baseline, current) if same else (baseline,):
                    if any(row[k] != result[k] for k in ("steps", "calls", "failure", "ok")):
                        raise ValueError(f"Different outcome at {row['pair']}, run {i}")
                entry[f"run{i}_same_requests"] = int(same)
                entry[f"run{i}_verified_ok"] = current["ok"] if same else None
            yield entry


def summary(rows):
    for i in (1, 2):
        missing = [r for r in rows if r[f"run{i}_same_requests"] == 0]
        unavailable = [r for r in rows if r[f"run{i}_same_requests"] is None]
        print("Run", i, "previously passed", sum(r[f"old{i}_ok"] for r in rows))
        print(
            "Verified",
            Counter(r[f"run{i}_verified_ok"] for r in rows if r[f"run{i}_same_requests"]),
        )
        if unavailable:
            print("API errors", *(r["case"] + "." + r["lang"] for r in unavailable))
        print("Need new answers", len(missing), *(r["case"] + "." + r["lang"] for r in missing))


def export(rows, path):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = list(audit())
    summary(rows)
    if args.csv:
        export(rows, args.csv)
