"""Данные парного эксперимента. Для проверки ключ и модель не нужны."""

import json
from zipfile import ZipFile

from evaluation import adaptive, comparison, report


def test_main_and_followup_are_separate_and_reproducible(tmp_path):
    rows = comparison.observations()
    focus = comparison.focus_pairs(rows)
    assert report.scores(rows[:80]) == dict(n=80, previous=74, current=77, improved=6, worse=3)
    assert report.scores(rows[80:]) == dict(n=28, previous=8, current=23, improved=16, worse=1)
    assert report.scores(focus) == dict(n=18, previous=10, current=15, improved=7, worse=2)
    assert len({(r["case"], r["lang"]) for _, r in focus}) == 18
    for name, group in [("adaptive.csv", rows), ("adaptive-focus.csv", focus)]:
        comparison.export(group, tmp_path / name)
        assert (tmp_path / name).read_bytes() == (comparison.RESULTS / name).read_bytes()


def test_additional_scores_follow_the_same_rules_for_both_agents(db):
    tasks = adaptive.tasks()
    rows = comparison.observations()
    for pair in rows[80:] + comparison.focus_pairs(rows):
        for r in pair:
            if r["case"] not in tasks or r["failure"] in report.NO_RESULT:
                continue
            failure = adaptive.grade(db, r["steps"][-1], tasks[r["case"]])
            assert r["failure"] == failure and r["ok"] == int(not failure)


def test_api_budget_includes_pilot_and_followup():
    counts = []
    with ZipFile(comparison.ARCHIVE) as archive:
        for stage in ("pilot", "check", "main", "focus"):
            rows = map(json.loads, archive.read(f"{stage}/results.jsonl").splitlines())
            ledger = archive.read(f"{stage}/requests.txt").decode().splitlines()
            calls = []
            for r in rows:
                assert r["calls"] == len(r["requests"])
                assert r["tokens"] == sum(q.get("tokens", 0) for q in r["requests"])
                for q in r["requests"]:
                    assert q["number"] == len(calls) + 1
                    calls.append(
                        f'{q["number"]} {r["case"]} {r["lang"]} {r["version"]} {q["turn"]}'
                    )
            assert calls == ledger
            counts.append(len(ledger))
    assert counts == [14, 6, 294, 35]
    assert sum(counts) == 349 <= 360
