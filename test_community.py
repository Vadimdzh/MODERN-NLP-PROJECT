import pytest

from agent import Session
from contracts import validate_call
from display import Text
from domain import load_catalog, pref
from test_agent import Model, app

db = load_catalog()
QUERY = "Большое русскоязычное коммьюнити, много кружков для игры в го, китайские рестораны, республиканская партия, казино"


def test_demographic_categories():
    group_names = [f for f in db["3651000"] if f.endswith("_nh_pct")] + ["hispanic_pct"]
    assert len(group_names) == 8
    for city in db.values():
        shares = [city[f] for f in group_names]
        assert sum(shares) == pytest.approx(100, abs=0.05)
        assert city["diversity_pct"] == pytest.approx(
            100 - sum(x * x / 100 for x in shares), abs=0.02
        )
        assert city["gop_state"] == int(city["gop_votes"] > city["dem_votes"])
        assert city["gop_margin_pp"] == pytest.approx(
            city["gop_vote_pct"] - city["dem_vote_pct"], abs=0.011
        )
    assert db["5363000"]["gop_state"] == 0 and db["4835000"]["gop_state"] == 1


@pytest.mark.parametrize(
    "query,party",
    [
        ("Только левый штат", 0),
        ("Только правый штат", 1),
        ("Only blue states", 0),
        ("Only Republican states", 1),
    ],
)
def test_hard_party(query, party):
    s = Session()
    s.turn(db, query)
    assert set(s.snapshot(db)["ordered_ids"]) == {
        k for k, c in db.items() if c["gop_state"] == party
    }


def test_language_and_politics_are_separate():
    s = Session()
    s.turn(db, QUERY)
    prefs = {p["feature"]: p["direction"] for p in s.current["preferences"]}
    assert prefs == {"gop_state": "max"}
    assert not s.current.get("interests")
    r = s.snapshot(db)
    assert set(r["ordered_ids"]) == set(db)
    assert "russian_community" in s.unverified
    assert {db[k]["gop_state"] for k in r["ordered_ids"]} == {0, 1}
    reply = Text("ru").response(s, db, r)
    assert (
        "казино" in reply and "китайских ресторанов" in reply and "игры в го" in reply
    )
    assert "рестораны и бары" not in reply
    if s.question:
        s.select_priority("gop_state")
        assert db[s.snapshot(db)["ordered_ids"][0]]["gop_state"] == 1


def test_share_and_ancestry():
    for text, metric, value in [
        ("Русское происхождение от 1%", "russian_ancestry_pct", 1),
        ("Доля иммигрантов от 20%", "foreign_born_pct", 20),
    ]:
        s = Session()
        s.turn(db, text)
        assert set(s.snapshot(db)["ordered_ids"]) == {
            k for k, c in db.items() if c[metric] is not None and c[metric] >= value
        }
    for metric, limit in [
        ("gop_state", 2),
        ("gop_margin_pp", 101),
    ]:
        with pytest.raises(ValueError):
            validate_call(
                "search",
                {"patch": {"bounds": [{"feature": metric, "lower": limit}]}},
                set(db),
            )


def test_model_and_comparison():
    s = Session()
    patch = {"preferences": [pref("russian_ancestry_pct", "max"), pref("gop_state", "min")]}
    api = Model(
        ("compare", {"places": ["5363000", "4835000"], "patch": patch}),
        ("finish", {"result_id": "r1"}),
    )
    s.turn(
        db, "Сравни Сиэтл и Хьюстон по доле жителей русского происхождения, предпочитаю левый штат", api
    )
    assert not s.error and set(s.snapshot(db)["rows"]) == set(s.focus)
    assert "gop_state" in api.calls[0][0][0]["content"]


def test_party_form():
    a = app()
    a.button[1].click().run()
    a.selectbox(key="form-0-ru-party").select(1)
    a.button(key="form-0-ru-go").click().run()
    assert not a.exception
    assert set(a.session_state.session.snapshot(db)["ordered_ids"]) == {
        k for k, c in db.items() if c["gop_state"] == 1
    }


def test_ancestry_comparison():
    from display import ancestry_table

    data, names = ancestry_table()
    assert data.groupby("place_id").size().eq(70).all()
    assert set(data.place_id) == set(db)
    assert set(data.ancestry) == set(names)
    assert not data.duplicated(["place_id", "code"]).any()
    assert all(
        r.share_pct == db[r.place_id]["russian_ancestry_pct"]
        for r in data[data.ancestry == "Russian"].itertuples()
    )
    a = app()
    a.chat_input[0].set_value("Сравни Нью-Йорк и Сиэтл по доле иммигрантов").run()
    assert not a.exception
    control = next(x for x in a.selectbox if x.key.startswith("ancestry-"))
    control.select("Russian").run()
    assert not a.exception
    assert any("Русское · 1,88%" in c.value for c in a.caption)
