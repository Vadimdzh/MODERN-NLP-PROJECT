"""Контроль сценариев, отчёта, подсчёта запросов. Без обращения к сети."""

from collections import Counter
from zipfile import ZipFile

import httpx
import pytest

from evaluation import live, report


def test_http_budget_survives_restart_and_counts_timeouts(tmp_path):
    path = tmp_path / "requests.txt"

    def timeout(request):
        raise httpx.ReadTimeout("timeout", request=request)

    meter = live.Meter(path, 1)
    meter.tag = ("L1", "ru", "test", 1)
    url = "https://api.deepseek.com/chat/completions"
    with httpx.Client(
        transport=httpx.MockTransport(timeout), event_hooks={"request": [meter.before]}
    ) as client:
        with pytest.raises(ValueError):
            client.post("https://example.org")
        assert meter.used == 0
        with pytest.raises(httpx.ReadTimeout):
            client.post(url, headers={"Authorization": "private"}, json={"secret": "private"})
    restarted = live.Meter(path, 1)
    with pytest.raises(TimeoutError):
        restarted.before(httpx.Request("POST", url))
    assert restarted.refused and restarted.used == 1
    assert path.read_text().splitlines() == ["1 L1 ru test 1"]


def test_experiment_panel_matches_saved_measurements(db):
    with ZipFile(report.RESULTS / "live1431.zip") as archive:
        rows = report.verify_dialogs(archive, "main", db)
        pairs = report.verify_pairs(archive)
    assert live.panel() == [[r["case"], r["lang"]] for r in rows]
    assert len({tuple(task) for task in live.panel()}) == 108
    assert Counter(row["lang"] for row in rows) == {"ru": 54, "en": 54}
    assert sum(r["ok"] for r in rows) == 100
    assert sum(r["calls"] for r in rows) == 190
    common = list(report.unchanged_tasks(rows))
    assert len(common) == 90 and list(map(sum, zip(*common))) == [81, 85, 84]
    assert len(pairs) == 36 and sum(r["both"] for r in pairs if r["method"] == "current") == 18


def test_followup_results_are_separate(db):
    with ZipFile(report.RESULTS / "followup1431.zip") as archive:
        rows = report.verify_dialogs(archive, "check8", db)
        target = report.verify_dialogs(archive, "checktarget", db)
    assert len(rows) == 8 and sum(r["ok"] for r in rows) == 7
    assert {(r["case"], r["lang"]) for r in target} == {("F4", "ru"), ("F4", "en")}
    assert all(r["ok"] for r in target)
