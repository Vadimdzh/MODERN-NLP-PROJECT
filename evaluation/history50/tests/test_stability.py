"""Проверки архивных результатов двух запусков. Сеть и веса E5 не нужны."""

import json
from collections import Counter
from zipfile import ZipFile

from evaluation import dialogs, paired, replay, stability


def test_same_agent_requests_and_scores(db):
    rows = stability.observations()
    cases = paired.cases()
    with ZipFile(replay.ARCHIVE) as baseline:
        final = json.loads(baseline.read("demo/plan.json"))
    with ZipFile(stability.ARCHIVE) as archive:
        for index in (1, 2):
            plan = json.loads(archive.read(f"run{index}/plan.json"))
            assert plan["files"] == final["files"] and plan["model"] == final["model"]
            assert plan["tasks"] == [list(pair) for pair in paired.panel()]
            ledger = []
            for triple in rows:
                r = triple[index]
                case = cases[r["case"]]
                assert r["version"] == "current" and r["calls"] == len(r["requests"]) > 0
                assert len(r["steps"]) == len(case[r["lang"]].split("|"))
                assert r["tokens"] == sum(q["tokens"] for q in r["requests"])
                for q in r["requests"]:
                    assert q["http"] == 200 and q["model"] == plan["model"]
                    assert q["number"] == len(ledger) + 1
                    ledger.append(f'{q["number"]} {r["case"]} {r["lang"]} current {q["turn"]}')
                e = case["expected"]
                error = dialogs.assess(db, r["steps"][-1], e)
                if "first_ask" in e and r["steps"][0]["topic"] != e["first_ask"]:
                    error = "first_clarification"
                assert r["failure"] == error and r["ok"] == int(not error)
            assert ledger == archive.read(f"run{index}/requests.txt").decode().splitlines()
            assert len(ledger) == 106 <= plan["limit"]


def test_stability_counts_and_csv(tmp_path):
    rows = stability.observations()
    assert [sum(r["ok"] for r in run) for run in zip(*rows)] == [77, 71, 77]
    assert Counter((a["ok"], b["ok"]) for _, a, b in rows) == {
        (1, 1): 69,
        (1, 0): 2,
        (0, 1): 8,
        (0, 0): 1,
    }
    rankings = [(stability.top3(a), stability.top3(b)) for _, a, b in rows]
    both = [(a, b) for a, b in rankings if a and b]
    assert len(both) == 58
    assert sum(a[0] == b[0] for a, b in both) == 55
    assert sum(a == b for a, b in both) == 52
    path = tmp_path / "stability.csv"
    stability.export(rows, path)
    assert path.read_bytes() == (stability.RESULTS / path.name).read_bytes()
