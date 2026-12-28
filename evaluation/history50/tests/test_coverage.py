"""Проверки сохранённых расходов, входов модели и результатов без ключа DeepSeek."""

import json
from zipfile import ZipFile

import pytest

from core import semantic
from evaluation import comparison, coverage, final108, paired, replay, report


def test_identical_panel_and_limited_requests():
    with ZipFile(final108.ARCHIVE) as before, ZipFile(coverage.ARCHIVE) as logs:
        old = json.loads(before.read("run1/plan.json"))
        fixed = json.loads(logs.read("run1/plan.json"))
        assert old["tasks"] == fixed["tasks"] and len(fixed["tasks"]) == 108
        assert set(old["files"]) == set(fixed["files"])
        assert {k for k in old["files"] if old["files"][k] != fixed["files"][k]} == {
            "core/agent.py",
            "core/deepseek.py",
        }
        total = 0
        for stage in (
            "pilot",
            "probe",
            "run1",
            "run2",
            "confirm",
            "retry",
            "fresh",
            "list",
            "recovery",
            "last",
        ):
            plan = json.loads(logs.read(stage + "/plan.json"))
            rows = list(map(json.loads, logs.read(stage + "/results.jsonl").splitlines()))
            assert plan["model"] == old["model"]
            assert len(rows) == len(plan["tasks"])
            if stage in ("run1", "run2"):
                assert plan["files"] == fixed["files"] and plan["tasks"] == old["tasks"]
                assert plan["previous"] is None and plan["limit"] == 400 - total
            ledger = []
            for n, r in enumerate(rows, 1):
                identity = [r["case"], r["lang"]]
                if "source" in r:
                    identity = [r["source"], *identity, r["source_pair"]]
                assert identity == plan["tasks"][n - 1]
                assert r["pair"] == n and r["version"] == "current"
                assert r["calls"] == len(r["requests"]) > 0
                assert r["tokens"] == sum(q.get("tokens", 0) for q in r["requests"])
                for q in r["requests"]:
                    assert q["number"] == len(ledger) + 1
                    ledger.append(f'{q["number"]} {r["case"]} {r["lang"]} current {q["turn"]}')
            assert ledger == logs.read(stage + "/requests.txt").decode().splitlines()
            assert len(ledger) <= plan["limit"] <= 400 - total
            total += len(ledger)
        assert total == 400


def test_probe_starts_with_exact_recorded_error():
    one, two = final108.runs(final108.ARCHIVE)
    with ZipFile(coverage.ARCHIVE) as logs:
        pilot = list(map(json.loads, logs.read("pilot/results.jsonl").splitlines()))
        sources = {"run1": one, "run2": two, "pilot": pilot}
        sources["main1"] = list(map(json.loads, logs.read("run1/results.jsonl").splitlines()))
        sources["fresh"] = list(map(json.loads, logs.read("fresh/results.jsonl").splitlines()))
        for stage in ("probe", "confirm", "retry", "list"):
            for r in map(json.loads, logs.read(stage + "/results.jsonl").splitlines()):
                source = sources[r["source"]][r["source_pair"] - 1]
                assert not source["ok"] and source["case"] == r["case"]
                assert source["lang"] == r["lang"] == "en"
                assert source["requests"][0]["tools"] == [r["draft"]]
                assert 1 <= r["calls"] <= 2


def test_four_series_and_csv(tmp_path):
    rows = coverage.observations()
    assert len(rows) == 108
    assert [sum(r["ok"] for r in run) for run in zip(*rows)] == [101, 100, 99, 102]
    assert [sum(r["calls"] for r in run) for run in zip(*rows)] == [162, 162, 168, 169]
    assert [sum(r["failure"] in report.SERVICE_ERRORS for r in run) for run in zip(*rows)] == [
        0,
        0,
        1,
        0,
    ]
    path = tmp_path / "coverage.csv"
    final108.export(rows, path, coverage.LABELS)
    assert path.read_bytes() == (comparison.RESULTS / path.name).read_bytes()


@pytest.mark.skipif(not (semantic.MODEL / "model.onnx").is_file(), reason="Install E5 weights")
def test_release_replays_the_corrected_english_profile(tmp_path, db):
    """Проверяем числовые веса и сохранение T01 сверх базовой оценки компонентов."""
    meter = paired.Meter(tmp_path / "offline.txt", 24)
    case = paired.cases()["L2"]
    with ZipFile(coverage.ARCHIVE) as logs:
        for stage in ("retry", "list", "last"):
            for row in map(json.loads, logs.read(stage + "/results.jsonl").splitlines()):
                if row["failure"] in report.SERVICE_ERRORS:
                    continue
                if "draft" in row:
                    first = dict(turn=1, model=paired.MODEL, tools=[row["draft"]])
                    row["requests"].insert(0, first)
                result = replay.replay(row, case, db, meter, working=True)
                assert result["ok"] and result["steps"] == row["steps"]
                profile = result["steps"][-1]["profile"]
                weights = {p["feature"]: p["weight"] for p in profile["preferences"]}
                assert weights["transit_pct"] == 3
                assert profile["interests"]["social"] and profile["interests"]["atmosphere"]
