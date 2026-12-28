"""Executable checks of source facts, tool payloads and selected acceptance oracles."""

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import pytest
from core.tools import validate_call

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "data/cities.csv").open(encoding="utf-8-sig", newline="") as f:
    ROWS = list(csv.DictReader(f))
DB = {c["place_id"]: c for c in ROWS}
CASES = {t["id"]: t for t in json.loads((ROOT / "examples/acceptance.json").read_bytes())}


def local_starts(city, work):
    start = datetime.fromisoformat("2027-01-01T" + work["start"]).replace(
        tzinfo=ZoneInfo(work["zone"])
    )
    local = ZoneInfo(city["tz"])
    return [(start + timedelta(days=i)).astimezone(local).strftime("%H:%M") for i in range(365)]


def test_catalog():
    assert len(ROWS) == len(DB) == 1431
    for city in ROWS:
        assert len(city) == 30 and all(city.values())
        assert len(city["place_id"]) == 7
        assert ZoneInfo(city["tz"])


@pytest.mark.parametrize("case", CASES.values(), ids=list(CASES))
def test_example(case):
    assert case["ru"] and case["en"]
    validate_call(case["tool"], case["args"], set(DB))


def test_guard():
    for tool, args in [
        ("sql", {}),
        ("search", {"patch": {"budget_usd": -1}}),
        ("why_city", {"place": "0000000"}),
        ("compare", {"places": ["1714000"] * 2}),
        ("search", {"patch": {"script": "invalid"}}),
    ]:
        with pytest.raises(ValueError):
            validate_call(tool, args, set(DB))


def test_demo_facts():
    t = CASES
    profile = t["T01"]["args"]["patch"]
    shifts = {k: local_starts(v, profile["work"]) for k, v in DB.items()}
    keys = [k for k in DB if min(shifts[k]) >= profile["work"]["earliest_local"]]
    for name in ("T01", "T02", "T04"):
        current = {**profile, **t["T02"]["args"]["patch"], **t[name]["args"]["patch"]}
        col = f"rent_{current['bedrooms']}br"
        want = t[name]["expected"]
        ids = [k for k in keys if int(DB[k][col]) <= current["budget_usd"]]
        assert len(ids) == want["eligible"]
        if ids:
            assert (
                sorted(ids, key=lambda k: (-float(DB[k]["transit_pct"]), int(DB[k][col]), k))[:3]
                == want["top"]
            )
        else:
            assert min(int(DB[k][col]) for k in keys) == want["min_budget"]
    rent = int(DB[t["T03"]["args"]["place"]]["rent_2br"])
    assert rent == t["T03"]["expected"]["rent_usd"]
    assert rent - profile["budget_usd"] == t["T03"]["expected"]["over_budget"]
    assert (
        sorted(c["city"] + ", " + c["state"] for c in ROWS if c["city"] == "Portland")
        == t["T05"]["args"]["choices"]
    )
    assert [[int(DB[k][f"rent_{b}br"]) for b in (1, 2)] for k in t["T06"]["args"]["places"]] == t[
        "T06"
    ]["expected"]["rent_pairs"]
    sim = t["T07"]["args"]
    assert (
        int(DB[sim["reference"]]["rent_1br"]) * (100 - sim["cheaper_pct"]) // 100
        == t["T07"]["expected"]["max_rent"]
    )
    phx = shifts[t["T08"]["args"]["place"]]
    assert phx[14] == t["T08"]["expected"]["local_jan"]
    assert phx[195] == t["T08"]["expected"]["local_jul"]
    assert t["T08"]["args"]["place"] not in keys
