"""Запуск настоящего app.py в Streamlit AppTest с тестовым HTTP-транспортом."""

import pytest
from streamlit.testing.v1 import AppTest

from core import semantic
from core.catalog import ROOT


@pytest.fixture
def ui(monkeypatch, api):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr("streamlit.secrets", {})
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()


def test_key_and_language(ui, api, cases):
    replies, requests = api
    assert not ui.exception and len(ui.session_state.agent.db) == 1431 and not ui.dataframe
    assert ui.chat_input[0].disabled and not requests
    ui.text_input(key="input_key").set_value("test").run()
    ui.segmented_control(key="language").set_value("EN").run()
    assert not ui.exception and not ui.chat_input[0].disabled
    replies.extend([("resolve_city", {"names": ["Chicago", "Denver", "Pittsburgh"]}), "T06"])
    ui.chat_input[0].set_value(cases["T06"]["en"]).run()
    assert not ui.exception and len(requests) == 2
    assert ui.session_state.agent.focus == cases["T06"]["args"]["places"]
    assert "Atmosphere and architecture" in ui.table[0].value.index
    ui.button[0].click().run()
    assert not ui.session_state.agent.focus and not ui.session_state.dialog
    assert not ui.chat_input[0].disabled and len(requests) == 2


def test_preview_and_failure(ui, api, cases):
    replies, requests = api
    ui.text_input(key="input_key").set_value("test").run()
    for name in ["T01", "T02", "T04"]:
        replies.append(name)
        ui.chat_input[0].set_value(cases[name]["ru"]).run()
        assert not ui.exception
    ui.button(key="alt0").click().run()
    assert ui.session_state.agent.current["budget_usd"] == 751
    assert "нет" not in ui.session_state.dialog[-1][1]
    next(b for b in ui.button if b.label == "Отмена").click().run()
    assert len(ui.session_state.agent.result.ids) == 535 and len(requests) == 3
    assert "535" in ui.session_state.dialog[-1][1]
    replies.append(401)
    ui.chat_input[0].set_value("Только океан").run()
    assert not ui.exception and "ключ" in ui.error[0].value
    assert len(ui.session_state.agent.result.ids) == 535
    replies.append(("search", {"patch": {"beach": "ocean"}}))
    next(b for b in ui.button if b.label == "Повторить запрос").click().run()
    assert requests[-1]["messages"][-1]["content"] == "Только океан"
    assert len(requests) == 5 and not ui.exception and not ui.error


def test_priority_shows_two_different_lists_even_when_leader_is_same(ui, api):
    replies, requests = api
    preferences = [{"feature": name, "direction": "max"} for name in ("population", "transit_pct")]
    replies.extend([("search", {"patch": {"preferences": preferences}}), ("ask_priority", {})])
    ui.text_input(key="input_key").set_value("test").run()
    ui.chat_input[0].set_value("Большой город и общественный транспорт").run()
    left, right = ui.session_state.agent.priority.top3
    assert left[0] == right[0] and set(left) != set(right)
    buttons = [b for b in ui.button if " → " in b.label]
    assert (
        len(buttons) == 2 and buttons[0].label.split(" → ")[1] != buttons[1].label.split(" → ")[1]
    )
    buttons[1].click().run()
    assert ui.session_state.agent.result.ids[:3] == right and len(requests) == 2
    assert not ui.exception


def test_examples_require_real_tool_selection(ui, api):
    replies, requests = api
    replies.append("T05")
    ui.text_input(key="input_key").set_value("test").run()
    ui.button[1].click().run()
    assert not ui.exception and len(requests) == 1
    assert requests[0]["messages"][-1]["content"] == "Хочу велик, сказку, пляж, людей"
    assert ui.session_state.agent.clarification.topic == "city"


@pytest.mark.skipif(not (semantic.MODEL / "model.onnx").is_file(), reason="Install E5 weights")
def test_lifestyle_and_optional_schools_keep_saved_limits(ui, api, cases):
    replies, requests = api
    transit = cases["T01"]["args"]["patch"]["preferences"][0]
    wishes = {
        "beach": "any",
        "preferences": [transit, {"feature": "bike_network", "direction": "max"}],
        "interests": {"atmosphere": "сказочные улочки", "social": "знакомства"},
    }
    search = ("search", {"patch": wishes, "unverified": ["рейтинг школ"]})
    replies.extend(["T01", search, ("ask_meaning", {})])
    ui.text_input(key="input_key").set_value("test").run()
    ui.chat_input[0].set_value(cases["T01"]["ru"]).run()
    ui.chat_input[0].set_value(
        "Ещё люблю велосипед, пляж, сказочные улочки и знакомства. Хорошо бы рейтинг школ."
    ).run()
    assert not ui.exception and len(requests) == 3
    assert ui.session_state.agent.meaning == "beach"
    state = ui.session_state
    assert "Не учтено · рейтинг школ" in state.dialog[-1][1]
    assert state.agent.current["budget_usd"] == 1400 and state.agent.current["work"]
    result = state.agent.result
    assert result.ids and not state.agent.clarification
    assert set(result.rows[result.ids[0]].contributions) == {
        "bike_network",
        "atmosphere",
        "social",
        "transit_pct",
    }
    assert any("Устойчивость" in e.label for e in ui.expander)
    lake_leader = state.agent.study.options["beach"]["lake"][0]
    outcome = "Озеро → " + state.agent.db[lake_leader]["label"]
    assert any(outcome in c.value for c in ui.caption)
    next(b for b in ui.button if b.label == "Озеро").click().run()
    assert not ui.exception and len(requests) == 3
    assert state.agent.result.ids[0] == lake_leader
    assert state.agent.current["beach"] == "lake" and not state.agent.meaning
    assert state.agent.current["budget_usd"] == 1400 and state.agent.current["work"]


def test_under_budget_shows_no_city_until_approval(ui, api):
    replies, requests = api
    replies.append(("search", {"patch": {"bedrooms": 1, "rent_under_usd": 392}}))
    ui.text_input(key="input_key").set_value("test").run()
    ui.chat_input[0].set_value("Строго дешевле $392, одна спальня").run()
    assert not ui.exception and not ui.session_state.agent.result.ids
    ui.button(key="alt0").click().run()
    assert ui.session_state.agent.profile["budget_usd"] == 391
    assert ui.session_state.agent.preview["budget_usd"] == 392
    next(b for b in ui.button if b.label == "Применить").click().run()
    assert ui.session_state.agent.profile["budget_usd"] == 392
    assert len(requests) == 1 and not ui.exception


def test_extra_cities_preview_and_apply_in_english(ui, api):
    replies, requests = api
    replies.extend(
        [("search", {"patch": {"bedrooms": 1, "budget_usd": 1400}}), ("tradeoffs", {"more": 5})]
    )
    ui.text_input(key="input_key").set_value("test").run()
    ui.segmented_control(key="language").set_value("EN").run()
    for msg in ("One bedroom up to $1400", "What budget would get five more cities?"):
        ui.chat_input[0].set_value(msg).run()
        assert not ui.exception
    assert "+$11" in ui.button(key="alt0").label
    ui.button(key="alt0").click().run()
    assert "882 → 887" in ui.info[0].value
    assert ui.session_state.agent.profile["budget_usd"] == 1400
    next(b for b in ui.button if b.label == "Apply").click().run()
    assert ui.session_state.agent.profile["budget_usd"] == 1411
    assert len(requests) == 2 and not ui.exception
