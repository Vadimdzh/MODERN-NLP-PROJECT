import json
import pytest
from benchmark import run_case, OUT
from agent import Session
from display import Text
from domain import load_catalog, pref, BEACHES
from test_agent import Model, app

db = load_catalog()
cases = [c for f in ["cases.json", "check.json"] for c in json.loads((OUT / f).read_bytes())]


@pytest.mark.parametrize("case", cases, ids=lambda c: c["id"])
@pytest.mark.parametrize("lang", ["ru", "en"])
def test_regression(case, lang):
    row = run_case(db, case, lang)
    assert row["ok"], row


def test_lifestyle_and_refinement():
    assert len(BEACHES) == 17 and set(BEACHES) <= set(db)
    s = Session()
    s.turn(db, "Хочу велик, сказку, пляж, людей")
    reply = Text("ru").response(s, db, s.snapshot(db))
    for part in ["Burlington", "North Beach", "6,01%", "Атмосферу", "общения", "Велосеть"]:
        assert part in reply
    s.turn(db, "Только океан")
    assert s.snapshot(db)["ordered_ids"][0] == "0667000"
    s.turn(db, "Теперь без пляжа")
    assert len(s.snapshot(db)["ordered_ids"]) == len(db)


def test_model_features_preserved_and_no_empty_profile_on_mandatory_gap():
    api = Model(
        (
            "search",
            {
                "patch": {
                    "beach": "any",
                    "preferences": [
                        pref("bike_pct", "max"),
                        pref("population", "max"),
                        pref("jan_f", "max"),
                    ],
                }
            },
        ),
        ("finish", {"result_id":"r1"}),
    )
    s = Session()
    s.turn(db, "Люблю велик, людей и пляж", api)
    assert [p["feature"] for p in s.current["preferences"]] == ["bike_pct","population","jan_f"]
    api = Model(("search", {"patch": {}, "unverified": ["schools"]}))
    api.auto_complete = True
    before = s.state.copy()
    s.turn(db, "Только хорошие школы", api)
    assert s.pending == "unsupported" and s.state == before


def test_user_interaction():
    a = app()
    a.text_input(key="input_key").set_value("not-a-key").run()
    a.button(key="T01").click().run()
    a.chat_input[0].set_value("Хочу велик, сказку, пляж, людей").run()
    assert "North Beach" in a.session_state.history[-1][1]
    assert a.session_state.session.snapshot(db)["eligible_count"] == 5
    next(b for b in a.button if b.label == "Только океан").click().run()
    assert not a.exception and a.session_state.session.current["beach"] == "ocean"
    assert a.session_state.session.current["budget_usd"] == 1400
    a.button[0].click().run()
    assert not a.exception and not a.session_state.history
    assert a.text_input(key="input_key").value == "not-a-key"
