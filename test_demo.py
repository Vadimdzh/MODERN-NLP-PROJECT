import json

from agent import Session, ToolFormatError, safe_diagnostics
from display import Text
from domain import pref
from test_agent import Model, DB, app

QUERY = (
    "Хочу жить в теплом городе, недалеко от побережья или недалеко от национального парка. "
    "Должна быть достаточно низкая безработица, и минимальная пешеходная инфраструктура. "
    "Преступность невысокая. Предпочтительно западное побережье. Бюджет аренды - 2200, "
    "1 спальня. Желательно левый штат. Работать буду дистанционно"
)
BAD = (
    "search",
    {
        "patch": {
            "preferences": [pref("walkability", "max")],
            "private_unknown": "private_value",
        }
    },
)
GOOD = (
    "search",
    {
        "patch": {
            "bedrooms": 1,
            "budget_usd": 2200,
            "preferences": [
                pref("jan_f", "max"),
                pref("coast_or_park_km", "min"),
                pref("unemployment_pct", "min"),
                pref("violent_rate", "min"),
                pref("pacific_state", "max", 1),
                pref("gop_state", "min", 1),
            ],
        },
        "unverified": ["walkability", "unknown wish"],
    },
)
DONE = ("finish", {"result_id": "r1"})


def test_complex_repair():
    api = Model(BAD, GOOD, DONE)
    s = Session()
    s.turn(DB, QUERY, api)
    repair = json.loads(api.calls[1][0][-1]["content"])["rejected_call"]
    assert repair["arguments"] == BAD[1]
    assert any(
        i["field"] == "patch.preferences.0.feature" and i["code"] == "literal_error"
        for i in repair["issues"]
    )
    assert "private" not in json.dumps(safe_diagnostics(s.diagnostics))
    assert s.trace == ["retry", "search", "finish"] and not s.error
    result = s.snapshot(DB)
    assert (
        result["profile"]["budget_usd"] == 2200 and result["profile"]["bedrooms"] == 1
    )
    assert "unknown wish" in Text("ru").response(s, DB, result)
    assert any(DB[k]["state"] not in ("CA", "OR", "WA") for k in result["ordered_ids"])


def test_distance_or():
    s = Session()
    s.local(
        DB,
        "search",
        {"patch": {"bounds": [{"feature": "coast_or_park_km", "upper": 50}]}},
    )
    expected = {
        k for k, v in DB.items() if v["coast_km"] <= 50 or v["national_park_km"] <= 50
    }
    assert set(s.snapshot(DB)["ordered_ids"]) == expected


def test_failed_retry_ui(monkeypatch):
    api = Model(ToolFormatError("invalid_json", "search", "{"), BAD, GOOD, DONE)
    monkeypatch.setattr("agent.DeepSeek", lambda key: api)
    a = app()
    a.text_input(key="input_key").set_value("demo").run()
    a.toggle(key="enabled").set_value(True).run()
    a.chat_input[0].set_value(QUERY).run()
    assert not a.exception
    s = a.session_state.session
    assert s.failed_query == QUERY and not s.state and s.error == "invalid"
    assert s.diagnostics[0]["issues"][0]["code"] == "invalid_json"
    a.toggle(key="debug_calls").set_value(True).run()
    assert not a.exception and len(a.json) >= 2
    next(b for b in a.button if b.label == "Повторить с DeepSeek").click().run()
    assert not a.exception and a.session_state.session.state["budget_usd"] == 2200
    assert len(api.calls) == 4


def test_climate_question_explains_options():
    s = Session()
    s.question = {
        "pair": ("jan_f", "jul_f"),
        "leaders": tuple(
            next(k for k, v in DB.items() if v["city"] == city)
            for city in ("San Diego", "Seattle")
        ),
    }
    s.status = "search"
    profile = {
        "bedrooms": 2,
        "preferences": [pref("jan_f", "max"), pref("jul_f", "min")],
    }
    result = {"ordered_ids": s.question["leaders"], "profile": profile}
    answer = Text("ru").response(s, DB, result)
    assert (
        "двумя спальнями" in answer
        and "более тёплая зима или более прохладное лето" in answer
    )
    assert "14,7 °C в январе" in answer and "19,5 °C в июле" in answer
    assert "cooler summers" in Text("en").response(s, DB, result)
    profile["preferences"] = [pref("jan_f", "min"), pref("jul_f", "near", target=68)]
    assert Text("ru").priority_label(profile, "jan_f") == "Более прохладная зима"
    assert "20,0 °C" in Text("ru").priority_label(profile, "jul_f")


COMPARE_TEXT = "Сравни Нью-Йорк, Сан-Франциско и Сиэтл для жизни, если мне важен нормальный теплый климат, зеленый город, низкая преступность, и небольшая безработица"
TRIO = ["3651000", "0667000", "5363000"]


def test_compare_uses_only_named_cities_after_incorrect_search():
    patch = {
        "preferences": [
            pref("jan_f", "max"),
            pref("violent_rate", "min"),
            pref("unemployment_pct", "min"),
        ],
        "interests": {"nature": "зелёный город"},
    }
    api = Model(
        ("search", {"patch": patch}),
        ("compare", {"places": TRIO, "patch": patch}),
        DONE,
    )
    s = Session(state={"state_code": "HI"})
    s.turn(DB, COMPARE_TEXT, api)
    assert s.trace == ["retry", "compare", "finish"]
    assert s.state == {"state_code": "HI"} and not s.question
    assert "search" not in api.calls[0][1]
    obs = json.loads(api.calls[-1][0][-1]["content"])
    assert obs["count"] == 3 and list(obs["rows"]) == TRIO and not obs["priority"]
    result = s.snapshot(DB)
    assert set(result["ordered_ids"]) == set(TRIO)
    assert "nature" in result["engines"]
    text = Text("ru").response(s, DB, result)
    assert all(DB[k]["city"] in text for k in TRIO)
    assert "Honolulu" not in text and "Scottsdale" not in text
    s.local(DB, "search", {"patch": {"bedrooms": 1}})
    assert not s.focus and s.comparison is None
    assert set(s.snapshot(DB)["ordered_ids"]) == {"1571550", "1514650"}


def test_named_comparison_app():
    a = app()
    a.chat_input[0].set_value(COMPARE_TEXT).run()
    assert not a.exception
    session = a.session_state.session
    assert session.focus == TRIO and not session.question
    assert {w["feature"] for w in session.comparison["preferences"]} == {
        "jan_f",
        "unemployment_pct",
        "violent_rate",
    }
    assert "nature" in session.comparison["interests"]
    assert list(a.dataframe[0].value.columns) == [DB[k]["label"] for k in TRIO]
    a.segmented_control(key="view1").set_value("map").run()
    assert not a.exception
