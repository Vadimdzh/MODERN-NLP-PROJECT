"""Проверка эксперимента на подставных HTTP-ответах. Ключ пользователя не читаем."""

import json
from collections import Counter
from zipfile import ZipFile

import httpx
import pytest

from evaluation import audit, paired, previous, replay, report
from evaluation.dialogs import assess


def test_panel_is_balanced_and_fixed():
    tasks = paired.panel()
    assert tasks[0] == ("L1", "ru")
    assert len(set(tasks)) == len(tasks) == 80
    assert Counter(language for _, language in tasks) == {"ru": 40, "en": 40}
    assert set(name for name, _ in tasks) == set(paired.cases())


def test_fixed_inputs_and_reference_scores():
    tasks = paired.panel()
    previous.check_inputs(paired.MODEL, tasks)
    with pytest.raises(ValueError):
        previous.check_inputs(paired.MODEL, tasks[::-1])
    before = [r for _, r in report.pairs()]
    assert report.checks(before, paired.cases()) == {
        "rent": 22,
        "required clarification": 10,
        "cycling": 5,
        "blocking questions": 9,
        "invalid": 5,
    }


@pytest.mark.skipif(
    not (paired.semantic.MODEL / "model.onnx").is_file(), reason="Install E5 weights"
)
def test_new_benchmark_runs_both_versions_and_respects_resume_budget(monkeypatch, tmp_path):
    seen = []

    def fake_run(old, db, case, lang, version, key, client, meter):
        assert old.Agent is not paired.Agent
        seen.append((case["id"], lang, version))
        meter.tag = case["id"], lang, version, 1
        meter.before(httpx.Request("POST", "https://api.deepseek.com/chat/completions"))
        return dict(case=case["id"], lang=lang, version=version, failure="", calls=1, ok=1)

    monkeypatch.setattr(paired, "run_one", fake_run)
    monkeypatch.setattr(paired.semantic, "match", lambda *args: {})
    output = tmp_path / "run"
    for resume in (False, True):
        paired.experiment("dummy", output, 2, paired.panel(), resume=resume, before_fixes=True)
    assert seen == [("L1", "ru", "previous"), ("L1", "ru", "current")]
    assert len((output / "requests.txt").read_bytes().splitlines()) == 2
    assert len(report.pairs(output / "results.jsonl")) == 1
    with pytest.raises(SystemExit):
        paired.experiment("dummy", output, 3, paired.panel(), resume=True, before_fixes=True)


def test_meter_counts_before_sending_and_refuses_other_hosts(tmp_path):
    meter = paired.Meter(tmp_path / "meter", 1)
    meter.tag = "S1", "en", "current", 1
    request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    with pytest.raises(ValueError):
        meter.before(httpx.Request("POST", "https://example.com/"))
    meter.before(request)
    with pytest.raises(TimeoutError):
        meter.before(request)
    assert meter.used == 1 and meter.refused
    assert paired.Meter(tmp_path / "meter", 1).used == 1


@pytest.mark.parametrize("source", [previous.previous_version, previous.before_fixes])
def test_same_calls_are_scored_from_both_actual_results(tmp_path, db, source):
    if source == previous.previous_version and not (paired.ROOT.parents[1] / ".git").exists():
        pytest.skip("Needs the historical Git revision")
    payload = {
        "patch": {
            "bedrooms": 1,
            "budget_usd": 1350,
            "preferences": [{"feature": "jan_f", "direction": "max", "weight": 2}],
        }
    }
    meter = paired.Meter(tmp_path / "meter", 2)
    sent = []

    def respond(request):
        sent.append(request.method)
        fn = dict(name="search", arguments=json.dumps(payload))
        msg = dict(
            role="assistant", content=None, tool_calls=[dict(id="id", type="function", function=fn)]
        )
        return httpx.Response(
            200,
            json=dict(
                id="stub",
                model="deepseek-flash",
                created=1,
                object="chat.completion",
                choices=[dict(index=0, finish_reason="tool_calls", message=msg)],
                usage=dict(prompt_tokens=5, completion_tokens=6, total_tokens=11),
            ),
        )

    hooks = {"request": [meter.before], "response": [meter.after]}
    with httpx.Client(transport=httpx.MockTransport(respond), event_hooks=hooks) as http:
        with source(db) as old:
            rows = [
                paired.run_one(old, db, paired.cases()["S1"], "ru", version, "dummy", http, meter)
                for version in ("previous", "current", "current")
            ]
    assert len(sent) == 2
    assert rows[-1]["failure"] == "limit"
    assert all(r["ok"] and r["tokens"] == 11 for r in rows[:2])
    assert rows[0]["steps"][-1]["ids"] == rows[1]["steps"][-1]["ids"]
    assert "dummy" not in json.dumps(rows)
    changed = rows[0]["steps"][-1]
    changed["ids"] = changed["ids"][1:]
    assert assess(db, changed, paired.cases()["S1"]["expected"]) == "eligibility"


def test_report_keeps_failures_and_excludes_incomplete_pairs(tmp_path):
    log = tmp_path / "results.jsonl"
    observations = []
    for pair, name, old, new in [
        (1, "D1", "api", ""),
        (2, "S1", "", "top3"),
        (3, "L1", "", "limit"),
    ]:
        for version, failure in [("previous", old), ("current", new)]:
            row = dict(
                pair=pair,
                case=name,
                lang="ru",
                version=version,
                failure=failure,
                ok=int(not failure),
            )
            observations.append(json.dumps(row))
    log.write_text("\n".join(observations), encoding="utf-8")
    rows = report.pairs(log)
    assert report.scores(rows) == dict(n=2, previous=1, current=1, improved=1, worse=1)
    assert list(report.interval(rows)) == [-1, 1]


def test_group_matches_original_labels():
    current = paired.cases()
    before = [
        c
        for name in ("cases", "check")
        for c in json.loads((paired.dialogs.DIR / "archive" / (name + ".json")).read_bytes())
    ]
    changed = {c["id"] for c in before if c["expected"] != current[c["id"]]["expected"]}
    assert changed == report.CHANGED
    counts = Counter(report.group(name) for name, _ in paired.panel())
    assert counts == dict(changed=13, same=51, challenge=16)


def test_archived_primary_results_match_the_plan_and_scores(db):
    rows = report.pairs()
    assert [(a["case"], a["lang"]) for a, _ in rows] == paired.panel()
    assert report.scores(rows) == dict(n=80, previous=54, current=56, improved=12, worse=10)
    assert sum(a["calls"] + b["calls"] for a, b in rows) == 229
    tasks = paired.cases()
    for pair in rows:
        for r in pair:
            assert r["calls"] == len(r["requests"])
            if r["failure"] == "invalid":
                continue
            expected = tasks[r["case"]]["expected"]
            if "first_ask" in expected and r["steps"][0]["topic"] != expected["first_ask"]:
                assert r["failure"] == "first_clarification"
            else:
                assert assess(db, r["steps"][-1], expected) == r["failure"]


def test_posthoc_checks_do_not_change_live_scores(db):
    rows, tasks = report.pairs(), paired.cases()
    original = json.dumps(rows)
    for version, count in zip(zip(*rows), (61, 57)):
        assert (
            sum(audit.accepts_commuting(r, tasks[r["case"]]["expected"], db) for r in version)
            == count
        )
    affected = [r for _, r in rows if list(audit.rent_calls(r))]
    assert len(affected) == 11
    replay = Counter((r["ok"], audit.recalculate(r, tasks[r["case"]], db)) for r in affected)
    assert replay == {(0, "ok"): 6, (1, "ok"): 2, (0, None): 1, (1, None): 2}
    assert json.dumps(rows) == original


def test_audit_rent_from_catalog_not_agent_profile(db):
    tasks = paired.cases()
    rows = report.pairs()
    for version, violations in zip(zip(*rows), (set(), {"C5.en", "E6.ru"})):
        statuses = {
            f"{r['case']}.{r['lang']}": report.budget_status(r, tasks[r["case"]]["expected"], db)
            for r in version
        }
        assert sum(bool(s) for s in statuses.values()) == 36
        assert {k for k, s in statuses.items() if s == "over_budget"} == violations


def test_fresh_comparison_uses_both_live_arms_and_same_tasks():
    rows = report.pairs(replay.ARCHIVE)
    assert [(a["case"], a["lang"]) for a, _ in rows] == paired.panel()
    assert report.scores(rows) == dict(n=80, previous=58, current=68, improved=18, worse=8)
    assert all(r["calls"] > 0 for pair in rows for r in pair)
    assert sum(a["calls"] + b["calls"] for a, b in rows) == 226
    with ZipFile(replay.ARCHIVE) as archive:
        counts = [
            len(archive.read(f"{run}/requests.txt").splitlines())
            for run in ("primary", "repeats", "interrupted", "check", "final", "demo")
        ]
    assert counts == [226, 9, 1, 41, 20, 2]
    assert sum(counts) <= 300
    assert Counter(row is primary for _, _, primary, row in replay.observations()) == {
        True: 66,
        False: 14,
    }


@pytest.mark.skipif(
    not (paired.semantic.MODEL / "model.onnx").is_file(), reason="Install E5 weights"
)
def test_saved_live_example_exercises_review_without_network(db, tmp_path):
    with ZipFile(replay.ARCHIVE) as archive:
        row = json.loads(archive.read("demo/results.jsonl"))
    assert (row["case"], row["lang"]) == ("L1", "ru")
    meter = paired.Meter(tmp_path / "offline.txt", 3)
    result = replay.replay(row, paired.cases()["L1"], db, meter)
    assert result["steps"] == row["steps"] and result["calls"] == 2
    assert result["ok"] and "population" not in result["steps"][0]["components"]
