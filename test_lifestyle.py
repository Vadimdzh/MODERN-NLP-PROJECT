import pytest
import lifestyle as ls
from agent import Session
from test_agent import Model, app
from domain import load_catalog, rank, pref
from display import Text

db = load_catalog()


def test_cards_and_metrics():
    assert set(db) == set(ls.CARDS) and len(db) == 50
    for key, city in db.items():
        assert 0 < city["bike_network"] <= 100 and 0 < city["park_bike"] <= 100
        assert set(ls.CARDS[key]) == set(ls.TOPICS)
        for card in ls.CARDS[key].values():
            assert card["place"] and card["en"] and card["ru"]
            assert ls.source(card).startswith("https://")
    assert [k for k in db if db[k]["bna_scope"] == "boroughs"] == ["3651000"]


@pytest.mark.parametrize(
    "query,metric",
    [
        ("Хочу развитую велосипедную инфраструктуру", "bike_network"),
        ("Good protected bike lanes", "bike_network"),
        ("Хочу ездить до парка на велосипеде", "park_bike"),
        ("Parks by bike", "park_bike"),
        ("I prefer cycling to work", "bike_pct"),
    ],
)
def test_separate_bike_metrics(query, metric):
    s = Session()
    s.turn(db, query)
    assert [x["feature"] for x in s.current["preferences"]] == [metric]
    assert s.snapshot(db)["ordered_ids"][0] == max(db, key=lambda k: db[k][metric])


def test_hard_filters_and_preview():
    s = Session()
    s.turn(db, "Одна спальня до $1350, люблю концерты и старинные дома")
    assert set(s.state["interests"]) == {"social", "atmosphere"}
    s.turn(db, "А если добавить лес и горы?")
    assert "nature" not in s.state["interests"] and s.preview["interests"]["nature"]
    r = s.snapshot(db)
    assert set(r["ordered_ids"]) == {k for k, c in db.items() if c["rent_1br"] <= 1350}
    assert all(0 <= r["rows"][k]["score"] <= 100.001 for k in r["ordered_ids"])
    s.decide(False)
    s.turn(db, "Убери концерты")
    assert set(s.current["interests"]) == {"atmosphere"}
    s.turn(db, "Теперь велодорожки")
    assert "atmosphere" in s.current["interests"]
    s.turn(db, "Сбрось образ жизни")
    assert not s.current["interests"] and s.current["budget_usd"] == 1350


def test_remote_parsing_and_conflict():
    api = Model(("ask", {"topic": "unsupported"}))
    api.auto_complete = True
    s = Session()
    s.turn(db, "Нужны джазовые клубы и старинные улицы", api)
    assert s.status == "search" and set(s.current["interests"]) == {"social", "atmosphere"}
    api = Model(("search", {"patch": {"preferences": [pref("bike_pct", "max")]}}))
    api.auto_complete = True
    s.turn(db, "Bike lanes", api, "en")
    assert [w["feature"] for w in s.current["preferences"]] == ["bike_network"]
    assert s.current["interests"]["social"]
    assert "population" not in s.current
    s.turn(db, "Почему не Сиэтл?")
    assert Text("ru").response(s, db, s.snapshot(db))


def test_dictionary_fallback(monkeypatch):
    monkeypatch.setattr(ls, "index", lambda: None)
    ls.match.cache_clear()
    try:
        r = rank(db, {"interests": {"social": "джаз", "nature": "xyzxyz"}})
        assert r["engines"] == {"social": "lexicon", "nature": "missing"}
        assert "jazz" in ls.CARDS[r["ordered_ids"][0]]["social"]["en"]
        assert "nature" not in r["rows"][r["ordered_ids"][0]]["contributions"]
    finally:
        ls.match.cache_clear()


def test_neural_search():
    if not (ls.MODEL / "model.onnx").exists():
        pytest.skip("Install optional E5 weights to test neural search")
    assert ls.index().shape == (50, 3, 2, 384)
    scores, mode = ls.match("social", "A night at the symphony")
    assert mode == "E5" and max(scores, key=scores.get) == "2507000"
    assert not ls.concepts("A night at the symphony")
    assert ls.infer_topic("Люблю классику и оркестры") == "social"


def test_lifestyle_ui():
    a = app()
    a.button(key="guide").click().run()
    assert not a.exception and len(a.session_state.session.current["interests"]) == 3
    a.segmented_control(key="language").set_value("EN").run()
    a.segmented_control(key="view1").set_value("compare").run()
    assert "Atmosphere and architecture" in a.dataframe[0].value.index
    a.button(key="clear_style").click().run()
    assert not a.exception and not a.session_state.session.current.get("interests")
