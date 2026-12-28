"""Воспроизводимость итогового замера. Без ключа и весов E5."""

import csv
import json
from zipfile import ZipFile

import pytest

from core import semantic
from core.agent import Agent
from core.deepseek import DeepSeek
from evaluation import adaptive, comparison, coverage, dialogs, final108, paired, replay, report


def test_identical_panel_model_and_budget():
    with ZipFile(comparison.ARCHIVE) as before:
        main = json.loads(before.read("main/plan.json"))
        fixed = json.loads(before.read("focus/plan.json"))
    total = 0
    rows = final108.observations()
    with ZipFile(final108.ARCHIVE) as archive:
        for i in (1, 2):
            plan = json.loads(archive.read(f"run{i}/plan.json"))
            assert plan["previous"] is None
            assert plan["model"] == main["model"] == fixed["model"]
            assert plan["tasks"] == main["tasks"] and plan["files"] == fixed["files"]
            assert plan["limit"] == 360 - total
            ledger = []
            for group in rows:
                row = group[i]
                assert row["version"] == "current" and row["calls"] == len(row["requests"]) > 0
                assert row["tokens"] == sum(q.get("tokens", 0) for q in row["requests"])
                for q in row["requests"]:
                    assert q["number"] == len(ledger) + 1
                    ledger.append(f'{q["number"]} {row["case"]} {row["lang"]} current {q["turn"]}')
            assert ledger == archive.read(f"run{i}/requests.txt").decode().splitlines()
            total += len(ledger)
    assert total <= 360


@pytest.mark.parametrize("source", [final108.observations, coverage.observations])
def test_same_grading_for_all_runs(db, source):
    tasks = paired.cases() | adaptive.tasks()
    for group in source():
        for r in group:
            case = tasks[r["case"]]
            expected = case["expected"]
            steps = r["steps"]
            if r["failure"] in report.NO_RESULT:
                assert not r["ok"]
                continue
            assert len(steps) == len(case[r["lang"]].split("|"))
            if "seed" in case:
                error = adaptive.grade(db, steps[-1], case)
            elif "first_ask" in expected and steps[0]["topic"] != expected["first_ask"]:
                error = "first_clarification"
            else:
                error = dialogs.assess(db, steps[-1], expected)
            assert error == r["failure"] and r["ok"] == int(not error)


def test_totals_rankings_and_csv(tmp_path):
    rows = final108.observations()
    before, first, second = zip(*rows)
    assert [sum(r["ok"] for r in run) for run in (before, first, second)] == [100, 101, 100]
    assert [sum(r["calls"] for r in run) for run in (before, first, second)] == [158, 162, 162]
    assert final108.outcomes(rows[:80]) == {(1, 1): 68, (1, 0): 5, (0, 1): 5, (0, 0): 2}
    assert final108.outcomes(rows[80:]) == {(1, 1): 27, (1, 0): 1}
    assert final108.rankings(rows) == dict(nonempty=75, leader=69, top3=68)
    assert [(a["case"], a["lang"]) for _, a, b in rows if not a["ok"] and not b["ok"]] == [
        ("L2", "en"),
        ("L5", "en"),
    ]
    path = tmp_path / "final108.csv"
    final108.export(rows, path)
    assert path.read_bytes() == (comparison.RESULTS / path.name).read_bytes()


def test_original_nested_preview_is_accepted_on_first_attempt(db, tmp_path):
    row = next(b for b, _, _ in final108.observations() if (b["case"], b["lang"]) == ("F5", "ru"))
    assert row["failure"] == "invalid" and row["calls"] == 2
    case = adaptive.tasks()["F5"]
    meter = paired.Meter(tmp_path / "offline.txt", 2)
    result = replay.replay(row, case, db, meter, working=True)
    assert result["ok"] and result["calls"] == 1
    state = result["steps"][-1]
    assert state["preview"] and state["saved"] == case["seed"] and len(state["ids"]) == 29


def test_replay_report_does_not_grade_changed_model_requests():
    with (comparison.RESULTS / "drafts.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    for data, (_, first, second) in zip(rows, final108.observations(), strict=True):
        for i, row in enumerate((first, second), 1):
            assert (data["case"], data["lang"]) == (row["case"], row["lang"])
            same = data[f"run{i}_same_requests"] == "1"
            assert data[f"old{i}_ok"] == str(row["ok"])
            assert data[f"run{i}_verified_ok"] == (str(row["ok"]) if same else "")
            if row["case"] in ("L2", "L5") and row["lang"] == "en":
                assert not same


@pytest.mark.parametrize("run", [1, 2])
@pytest.mark.parametrize("name", ["L2", "L5"])
def test_old_incomplete_drafts_get_one_review(name, run, api, db, cases, monkeypatch):
    """Имитируем самопроверку, соединив ошибочный черновик с прежним успешным ответом."""
    monkeypatch.setattr(semantic, "match", lambda *_: dict.fromkeys(db, 0.5))
    case = paired.cases()[name]
    group = next(g for g in final108.observations() if (g[0]["case"], g[0]["lang"]) == (name, "en"))
    good, bad = group[0], group[run]
    assert good["ok"] and not bad["ok"]
    replies, requests = api
    for response in [bad["requests"][0], *good["requests"]]:
        (tool,) = response["tools"]
        replies.append((tool["name"], json.loads(tool["arguments"])))
    seed = cases["T01"]["args"]["patch"] if name == "L2" else {}
    agent = Agent(db, seed)
    agent.turn(case["en"], DeepSeek("test"), "en")
    assert requests[1]["messages"][-1]["role"] == "tool"
    assert requests[0]["tools"] == requests[1]["tools"]
    assert not replies and len(requests) <= 3 and not agent.clarification
    assert agent.profile == good["steps"][-1]["saved"]
    assert not dialogs.assess(db, dialogs.snapshot(agent), case["expected"])
