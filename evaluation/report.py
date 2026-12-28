"""Перепроверка опубликованных результатов из журналов. Без сети, ключа и весов E5."""

import argparse
import csv
import json
from hashlib import sha256
from statistics import median
from zipfile import ZipFile

import numpy as np
import pandas as pd

from core.catalog import ROOT, load_catalog
from . import direct, live

RESULTS = live.DIR / "results"


def records(archive, stage):
    rows = [json.loads(line) for line in archive.read(f"{stage}/results.jsonl").splitlines()]
    calls = [call for r in rows for call in r["requests"]]
    ledger = archive.read(f"{stage}/requests.txt").splitlines()
    if [q["number"] for q in calls] != list(range(1, len(ledger) + 1)):
        raise ValueError(f"{stage}: неполный журнал")
    if any(q.get("http") != 200 for q in calls):
        raise ValueError(f"{stage}: ошибка API")
    return rows


def verify_dialogs(archive, stage, db):
    plan = json.loads(archive.read(f"{stage}/plan.json"))
    for name, digest in plan["files"].items():
        stored = "measured/" + name
        if stage == "check8" and name == "core/deepseek.py":
            # Первая перепроверка предшествовала проверке потери найденного города.
            with ZipFile(RESULTS / "live1431.zip") as original:
                data = original.read(stored)
        elif stored in archive.namelist():
            data = archive.read(stored)
        else:
            data = (ROOT / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Данные изменились: {name}")
    rows = records(archive, stage)
    if [[r["case"], r["lang"]] for r in rows] != plan["tasks"]:
        raise ValueError(f"{stage}: состав или порядок заданий изменился")
    cases = live.cases()
    for r in rows:
        case = cases[r["case"]]
        complete = len(r["steps"]) == len(case[r["lang"]].split("|"))
        failure = live.grade(db, case, r["steps"]) if complete else "invalid"
        if failure != r["failure"] or r["ok"] != int(not failure):
            raise ValueError(f"Изменилась оценка {case['id']}.{r['lang']}")
    return rows


def verify_pairs(archive):
    db, tasks = direct.dataset()
    sample = archive.read("direct/sample.csv").decode("utf-8").replace("\r\n", "\n")
    if sample != direct.table(db):
        raise ValueError("Исходная таблица изменилась")
    rows = records(archive, "direct")
    for case, lang in tasks:
        pair = [r for r in rows if (r["case"], r["lang"]) == (case["id"], lang)]
        if sorted(r["method"] for r in pair) != ["current", "direct"]:
            raise ValueError(f"Неполная пара {case['id']}.{lang}")
        for r in pair:
            checks = direct.quality(db, case, r["top"], r["count"])
            if any(r[k] != v for k, v in checks.items()):
                raise ValueError(f"Изменилась оценка {r['method']} {case['id']}")
    if len(rows) != 2 * len(tasks):
        raise ValueError("Лишние результаты вне запланированных пар")
    return rows


def unchanged_tasks(rows):
    """Совпадают текст, начальные условия и разметка. Сами каталоги разные."""
    cases = live.cases()
    l2 = json.loads((ROOT / "examples/acceptance.json").read_bytes())[0]["args"]["patch"]
    old_path = live.DIR / "history50/evaluation/results/coverage.csv"
    with old_path.open(encoding="utf-8-sig", newline="") as src:
        for new, old in zip(rows, csv.DictReader(src), strict=True):
            key, lang = new["case"], new["lang"]
            if (key, lang) != (old["case"], old["lang"]):
                raise ValueError("Разный порядок диалогов")
            case = cases[key]
            initial = l2 if key == "L2" else case.get("seed", {})
            if (
                old["query"] == case[lang]
                and json.loads(old["initial_profile"]) == initial
                and json.loads(old["expected"]) == case["expected"]
            ):
                yield int(old["new1_ok"]), int(old["new2_ok"]), new["ok"]


def write_tables(db, rows, pairs):
    """Сводки для просмотра в Excel. Журналы исходных ответов остаются неизменными."""
    cases = live.cases()

    def labels(ids):
        return " | ".join(db[k]["label"] if k in db else k for k in ids[:3])

    def common(r):
        key, lang = r["case"], r["lang"]
        return dict(case=key, lang=lang, query=cases[key][lang], calls=r["calls"], ms=r["ms"])

    dialogs = []
    for r in rows:
        last = r["steps"][-1]
        complete = len(r["turn_ms"]) == len(r["steps"])
        ranked = complete and last["action"] in ("search", "similar")
        dialogs.append(
            dict(
                **common(r),
                ok=r["ok"],
                failure=r["failure"],
                trace=" | ".join(" -> ".join(s["trace"]) for s in r["steps"]),
                eligible=len(last["ids"]) if ranked else None,
                top=labels(last["ids"]) if ranked else "",
                focus=labels(last["focus"]) if complete else "",
            )
        )
    comparison = [
        dict(
            **common(r),
            method=r["method"],
            top=labels(r["top"]),
            count=r["count"],
            expected_top=labels(r["expected_top"]),
            expected_count=r["expected_count"],
            correct_top=r["correct_top"],
            eligible_top=r["eligible_top"],
            correct_count=r["correct_count"],
            both=r["both"],
        )
        for r in pairs
    ]
    for name, items in [("dialogs", dialogs), ("pairs", comparison)]:
        pd.DataFrame(items).to_csv(
            RESULTS / f"{name}1431.csv",
            index=False,
            encoding="utf-8-sig",
            float_format="%.0f",
            lineterminator="\n",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true", help="Обновить две таблицы результатов")
    args = parser.parse_args()
    db = load_catalog()
    with ZipFile(RESULTS / "live1431.zip") as primary, ZipFile(
        RESULTS / "followup1431.zip"
    ) as other:
        rows = verify_dialogs(primary, "main", db)
        print("Основной прогон", sum(r["ok"] for r in rows), "/", len(rows))
        for lang in ("ru", "en"):
            group = [r for r in rows if r["lang"] == lang]
            errors = [r["case"] for r in group if not r["ok"]]
            print(lang, len(group) - len(errors), "/", len(group), "ошибки", *errors)
        shared = list(unchanged_tasks(rows))
        print(
            "Совпадают условия", len(shared), "успехи (старые два / новый)", *map(sum, zip(*shared))
        )
        times = [ms for r in rows for ms in r["turn_ms"]]
        for name, values in [("Реплики", times), ("Диалоги", [r["ms"] for r in rows])]:
            print(
                name,
                len(values),
                "медиана, p95 (мс)",
                median(values),
                round(np.percentile(values, 95), 2),
            )
        pairs = verify_pairs(primary)
        if args.csv:
            write_tables(db, rows, pairs)
        print("Метод, верный порядок, допустимость, верный размер выборки, медиана (мс)")
        for method in ("direct", "current"):
            group = [r for r in pairs if r["method"] == method]
            scores = [
                sum(r[k] for r in group) for k in ("correct_top", "eligible_top", "correct_count")
            ]
            print(method, *scores, median(r["ms"] for r in group))
        for stage in ("check8", "checktarget"):
            group = verify_dialogs(other, stage, db)
            print("Отдельная проверка", stage, sum(r["ok"] for r in group), "/", len(group))
        calls = {
            name.split("/")[0]: len(z.read(name).splitlines())
            for z in (primary, other)
            for name in z.namelist()
            if name.endswith("/requests.txt")
        }
        print("Попытки HTTP", calls, "всего", sum(calls.values()))


if __name__ == "__main__":
    main()
