import json
import pytest
from streamlit.testing.v1 import AppTest

from agent import Session, DeepSeek
from display import Text
from domain import ROOT, load_catalog, pref, rank

DB = load_catalog()
EX = {x["id"]: x for x in json.loads((ROOT / "examples/acceptance.json").read_bytes())}


@pytest.mark.parametrize("lang", ["ru", "en"])
def test_acceptance(lang):
    s = Session()
    for ident in ["T01", "T08", "T02", "T03", "T04"]:
        c = EX[ident]
        s.turn(DB, c[lang])
        r = s.snapshot(DB)
        exp = c["expected"]
        assert s.trace[0] == c["tool"]
        if "eligible" in exp:
            assert r["eligible_count"] == exp["eligible"]
        if "top" in exp:
            assert r["ordered_ids"][:3] == exp["top"]
        if ident == "T03":
            assert "+$67" in Text(lang).response(s, DB, r)
        if ident == "T08":
            assert list(r["rows"][s.focus[0]]["times"]) == ["06:00", "07:00"]
    assert s.state["budget_usd"] == 1400 and s.current["budget_usd"] == 1000
    assert r["alternatives"][0]["patch"] == {"budget_usd": 1043}
    s.decide(False)
    assert s.snapshot(DB)["eligible_count"] == 8
    s.turn(DB, EX["T04"][lang])
    s.local(DB, "search", {"patch": s.snapshot(DB)["alternatives"][0]["patch"], "preview": True})
    s.decide(True)
    assert s.snapshot(DB)["eligible_count"] == 1
    s = Session()
    s.turn(DB, EX["T05"][lang])
    assert s.pending == "city"
    s.turn(DB, "Portland, ME")
    assert s.pending == "preserve"
    s.turn(DB, "Climate")
    assert s.state["similar"]["reference"] == "2360545"
    s = Session()
    s.turn(DB, EX["T06"][lang])
    assert s.focus == EX["T06"]["args"]["places"] and not s.state
    s.turn(DB, EX["T07"][lang])
    r = s.snapshot(DB)
    assert r["profile"]["budget_usd"] == 1718
    assert "0667000" not in r["ordered_ids"]
    assert all(r["rows"][k]["rent"] <= 1718 for k in r["ordered_ids"])


def test_questions_boundaries_and_reset():
    s = Session()
    s.turn(DB, "Аренда до $1325")
    assert s.pending == "bedrooms"
    s.turn(DB, "Одна спальня")
    assert "1714000" in s.snapshot(DB)["ordered_ids"]
    s.turn(DB, "Хочу тепло зимой и общественный транспорт")
    assert s.question and s.question["value"] >= 0.25
    leader = s.question["leaders"][s.question["pair"].index("transit_pct")]
    s.turn(DB, "Public transit")
    assert s.snapshot(DB)["ordered_ids"][0] == leader
    assert s.question is None
    s.turn(DB, "Только школы с хорошим рейтингом")
    assert s.pending == "unsupported"


def test_numeric_constraints_and_similarity():
    s = Session()
    s.local(
        DB,
        "search",
        {
            "patch": {
                "bounds": [
                    dict(feature="hot_days", upper=0),
                    dict(feature="population", lower=20000000),
                ]
            }
        },
    )
    assert not s.snapshot(DB)["ordered_ids"]
    best = s.snapshot(DB)["alternatives"][0]
    assert rank(DB, {**s.state, **best["patch"]})["eligible_count"] == best["count"] > 0
    p = {"preferences": [pref("jan_f", "near", 2, 40)]}
    x = rank(DB, p)
    y = rank(DB, {**p, "exclude": [x["ordered_ids"][0]]})
    for k in y["ordered_ids"]:
        assert x["rows"][k] == y["rows"][k]
    assert x["ordered_ids"][1:] == y["ordered_ids"]


class Model:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def __call__(self, messages, allowed, timeout):
        self.calls.append((messages.copy(), allowed))
        assert 0 < timeout <= 7
        answer = next(self.responses)
        if isinstance(answer, Exception):
            raise answer
        return (*answer, "call_id", 55)


def test_remote_loop():
    api = Model(("search", EX["T01"]["args"]), ("finish", {"result_id": "r1"}))
    s = Session()
    s.turn(DB, EX["T01"]["en"], api, "en")
    assert s.trace == ["search", "finish"] and not s.error and s.tokens == 110
    last = api.calls[1][0][-1]
    assert last["role"] == "tool" and json.loads(last["content"])["count"] == 24
    api = Model(
        ("search", {"patch": {"budget_usd": 500}, "preview": True}),
        ("propose_relaxations", {"result_id": "r2"}),
    )
    s.turn(DB, "preview", api)
    assert s.trace == ["search", "propose_relaxations"] and s.preview
    s.decide(False)
    api = Model(
        ("compare", EX["T06"]["args"]),
        ("finish", {"result_id": "r99"}),
        ("finish", {"result_id": "r4"}),
    )
    s.turn(DB, "compare", api)
    assert s.trace == ["compare", "retry", "finish"]
    assert not s.error


def test_api_failure_never_erases_profile():
    s = Session()
    s.turn(DB, EX["T01"]["ru"])
    old = s.state.copy()
    for api in [
        Model(TimeoutError()),
        Model(("shell", {}), ("shell", {})),
        Model(("search", dict(patch=dict(budget_usd=-1))), ValueError()),
    ]:
        s.turn(DB, "invalid", api)
        assert s.error and s.state == old and len(api.calls) <= 2
    s.turn(DB, "two bedrooms", Model(("search", EX["T02"]["args"]), TimeoutError()))
    assert s.state["bedrooms"] == 2 and s.snapshot(DB)["eligible_count"] == 8
    assert s.error == "network"


def test_preview_is_guarded():
    s = Session()
    s.turn(DB, EX["T01"]["en"])
    api = Model(("search", {"patch": {"budget_usd": 900}}), ("finish", {"result_id": "r2"}))
    s.turn(DB, "What if the limit is $900?", api)
    assert s.preview["budget_usd"] == 900 and s.state["budget_usd"] == 1400


def test_strict_budget_and_unsupported():
    s = Session()
    s.turn(DB, "One bedroom under $1325")
    assert "1714000" in s.snapshot(DB)["excluded"]
    s.turn(DB, "I need mountains and warm winters")
    assert s.pending == "unsupported" and s.current["budget_usd"] == 1324


def test_remote_clarification():
    s = Session()
    api = Model(
        ("search", {"patch": {"preferences": [pref("jan_f", "max"), pref("transit_pct", "max")]}}),
        ("ask", {"topic": "priority"}),
    )
    s.turn(DB, "winter and transport", api)
    assert s.pending == "priority" and s.asked == 1
    assert s.question and "ask" in api.calls[-1][1]


def test_real_sdk_adapter_with_fake_http():
    import httpx

    def response(req):
        data = json.loads(req.content)
        assert str(req.url) == "https://api.deepseek.com/chat/completions"
        assert data["thinking"] == {"type": "disabled"}
        name, args = (
            ("finish", dict(result_id="r1"))
            if len(data["messages"]) > 3
            else ("search", EX["T01"]["args"])
        )
        assert data["tools"][0]["function"]["name"] == name
        return httpx.Response(
            200,
            json=dict(
                id="demo",
                object="chat.completion",
                created=1,
                model="deepseek-flash",
                choices=[
                    dict(
                        index=0,
                        finish_reason="tool_calls",
                        message=dict(
                            role="assistant",
                            content=None,
                            tool_calls=[
                                dict(
                                    id="fake",
                                    type="function",
                                    function=dict(name=name, arguments=json.dumps(args)),
                                )
                            ],
                        ),
                    )
                ],
            ),
        )

    adapter = DeepSeek("not-a-real-key")
    adapter.client = adapter.client.with_options(
        http_client=httpx.Client(transport=httpx.MockTransport(response))
    )
    s = Session()
    s.turn(DB, "test", adapter)
    assert s.trace == ["search", "finish"] and not s.error


def app():
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not a.exception
    return a


def test_app():
    a = app()
    a.button(key="T01").click().run()
    assert a.session_state.session.snapshot(DB)["eligible_count"] == 24
    a.segmented_control(key="language").set_value("EN").run()
    assert a.session_state.session.state["budget_usd"] == 1400
    a.button(key="follow0").click().run()
    assert "Pittsburgh" in a.session_state.history[-1][1]
    a.chat_input[0].set_value("Why not Chicago?").run()
    assert "+$67" in a.session_state.history[-1][1]
    a.button(key="follow1").click().run()
    assert a.session_state.session.preview["budget_usd"] == 1000
    a.button(key="decision1").click().run()
    assert a.session_state.session.state["budget_usd"] == 1400 and not a.exception
    a.button[0].click().run()
    assert not a.exception and not a.session_state.history


def test_editor():
    a = app()
    a.button[1].click().run()
    assert not a.exception
    a.number_input(key="form-0-ru-cap").set_value(1400)
    a.selectbox(key="form-0-ru-beds").select(2)
    a.button(key="form-0-ru-go").click().run()
    assert not a.exception and a.session_state.session.current["budget_usd"] == 1400


def test_comparison_and_similar_ui():
    a = app()
    a.button(key="T06").click().run()
    assert not a.exception and len(a.session_state.session.focus) == 3
    a.button[0].click().run()
    a.button(key="T07").click().run()
    assert not a.exception and a.session_state.session.snapshot(DB)["profile"]["budget_usd"] == 1718
    a.segmented_control(key="view1").set_value("all").run()
    assert not a.exception and len(a.dataframe[0].value) == 50
    a.segmented_control(key="view1").set_value("compare").run()
    assert not a.exception and len(a.dataframe[0].value.columns) == 3
