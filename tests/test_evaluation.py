"""Воспроизводимость разметки и лимит платного прогона. Реальных запросов нет."""

import json

import pytest

from core import semantic
from evaluation.dialogs import DIR, expected_ids, run_case
from evaluation.simulate import simulate


@pytest.mark.parametrize("filename,count", [("cases", 32), ("check", 16)])
def test_dialog_sets(filename, count, db):
    cases = json.loads((DIR / (filename + ".json")).read_bytes())
    assert len(cases) == len({case["id"] for case in cases}) == count
    for case in cases:
        assert case["ru"] and case["en"]
        if "sort" in case["expected"]:
            valid = expected_ids(db, case["expected"])
            assert valid and len(valid) == len(set(valid))
            if case["id"] in {"D5", "L8"}:
                assert len(valid) == {"D5": 385, "L8": 24}[case["id"]]


def test_api_budget_includes_retries_and_initial_profile(db, api):
    replies, requests = api
    replies.extend([("invalid", {}), "T01"])
    case = json.loads((DIR / "check.json").read_bytes())[1]
    result = run_case(db, case, "ru", "test", 1)
    assert result["failure"] == "limit" and result["calls"] == len(requests) == 1
    assert json.loads(requests[0]["messages"][1]["content"])["profile"]["budget_usd"] == 1400


def test_preview_is_evaluated_on_last_message(db, api):
    replies, _ = api
    case = next(c for c in json.loads((DIR / "check.json").read_bytes()) if c["id"] == "V5")
    replies.extend(
        [
            ("search", {"patch": {"bedrooms": 2, "budget_usd": 1000}}),
            ("search", {"patch": {"budget_usd": 1600}, "preview": True}),
        ]
    )
    result = run_case(db, case, "en", "test", 2)
    assert result["calls"] == 2 and result["ok"] == 1


def test_simulation_is_deterministic():
    rows = simulate(n=5)
    assert len(rows) == 15 and rows == simulate(n=5)
    assert all(0 <= row["ndcg"] <= 1 for row in rows)


@pytest.mark.skipif(not (semantic.MODEL / "model.onnx").is_file(), reason="Install E5 weights")
def test_semantic_results():
    from evaluation.semantic import evaluate

    rows = evaluate()
    hits = {m: sum(r["hit"] for r in rows if r["method"] == m) for m in ["e5", "words"]}
    assert len(rows) == 60 and hits["e5"] > hits["words"]
