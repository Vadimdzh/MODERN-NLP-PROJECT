from agent import Session
from domain import FEATURES, load_catalog, pref, rank, relaxations
from display import Text

db = load_catalog()


def test_extended_catalog():
    assert len(FEATURES) == 53
    assert {c["region"] for c in db.values()} == {
        "West",
        "Midwest",
        "South",
        "Northeast",
    }
    assert all((55 < c["lat"] < 72 and -170 < c["lon"] < -130) if c["state"] == "AK" else (18 < c["lat"] < 23 and -161 < c["lon"] < -154) if c["state"] == "HI" else (24 < c["lat"] < 50 and -125 < c["lon"] < -65) for c in db.values())
    for f in FEATURES[12:]:
        r = rank(db, {"preferences": [pref(f, "min")]})
        ids = r["ordered_ids"]
        expected = {"snow_cm": 90, "violent_rate": 154, "pm25": 154}
        assert len(ids) == expected.get(f, len(db))
        assert db[ids[0]][f] == min(c[f] for c in db.values() if c[f] is not None)
        assert Text("ru").label(f)


def test_coast_region():
    session = Session()
    session.turn(db, "На западе США, до океана до 100 км, чистый воздух")
    r = session.snapshot(db)
    assert r["profile"]["region"] == "West"
    assert not r["profile"]["beach"] and not r["profile"]["budget_usd"]
    assert r["profile"]["preferences"][0]["feature"] == "pm25"
    assert set(r["ordered_ids"]) == {
        k for k, c in db.items() if c["region"] == "West" and c["coast_km"] <= 100 and c["pm25"] is not None
    }
    assert ("pm25", "missing", None, None) in r["excluded"]["0236400"]
    session.turn(db, "любой регион")
    assert not session.current["region"]


def test_unknown_snow():
    p = {"region": "West", "bounds": [{"feature": "snow_cm", "upper": 0}]}
    r = rank(db, p)
    assert r["excluded"]["0820000"][0][1] == "missing"
    assert all(db[k]["snow_cm"] == 0 for k in r["ordered_ids"])
    relaxations(db, p, r)


def test_city_income_not_personal_budget():
    s = Session()
    s.turn(db, "Средний Запад, медианный доход от $60000, безработица до 6%")
    r = s.snapshot(db)
    assert r["profile"]["region"] == "Midwest"
    assert len(r["profile"]["bounds"]) == 2 and not r["profile"]["budget_usd"]
    assert r["ordered_ids"]
    assert all(
        db[k]["income_usd"] >= 60000 and db[k]["unemployment_pct"] <= 6
        for k in r["ordered_ids"]
    )


def test_crime_coverage_and_rate():
    s = Session()
    s.turn(db, "Хочу город с низкой преступностью")
    r = s.snapshot(db)
    assert r["eligible_count"] == 154
    assert set(r["excluded"]) == {"1253000", "1235000", "1514650"}
    assert all(v[0][1] == "missing" for v in r["excluded"].values())
    ids = r["ordered_ids"]
    assert ids == sorted(ids, key=lambda k: db[k]["violent_rate"])
    for k in ids:
        c = db[k]
        assert c["violent_rate"] == round(
            100000 * c["violent_count"] / c["fbi_population"], 2
        )
    assert (
        sum(
            c["snow_cm"] is not None and c["violent_rate"] is not None
            for c in db.values()
        )
        == 88
    )


def test_crime_limit_no_rent():
    s = Session()
    s.turn(db, "Средний Запад, преступность до 500 на 100 тысяч")
    r = s.snapshot(db)
    assert not r["profile"]["budget_usd"]
    assert "3137000" in r["ordered_ids"] and "3916000" not in r["ordered_ids"]
    assert all(db[k]["violent_rate"] <= 500 for k in r["ordered_ids"])
    s.turn(db, "Сравни Омаху и Кливленд")
    assert set(s.focus) == {"3137000", "3916000"}


def test_articles_and_followup():
    from retrieval import DOCS, vectors, evidence
    from lifestyle import CITIES

    assert {d["city"] for d in DOCS} == set(CITIES)
    assert vectors().shape == (len(DOCS), 384)
    assert all(
        d["url"].startswith(
            ("https://en.wikipedia.org/wiki/", "https://en.wikivoyage.org/wiki/")
        )
        for d in DOCS
    )
    s = Session()
    s.turn(db, "На западе США, одна спальня до $1800, люблю джаз и лесные тропы")
    assert set(s.current["interests"]) == {"social", "nature"}
    s.turn(db, "Покажи города с низкой преступностью")
    r = s.snapshot(db)
    assert r["ordered_ids"] and all(
        db[k]["region"] == "West" and db[k]["rent_1br"] <= 1800
        for k in r["ordered_ids"]
    )
    if r["engines"]["social"] == "E5":
        k = r["ordered_ids"][0]
        assert evidence(k, "social", s.current["interests"]["social"])["city"] == k
    s.turn(db, "Сравни Портленд, Орегон и Сиэтл")
    assert s.focus == ["4159000", "5363000"]


def test_overlapping_names_and_distance():
    from local_intent import locations

    assert locations(db, "North Las Vegas") == ["3251800"]
    assert db["4803000"]["pm25"] is None
    assert (
        sum(
            all(c[f] is not None for f in ("snow_cm", "pm25", "violent_rate"))
            for c in db.values()
        )
        == 85
    )


def test_family_park_only_explicit_local_retry():
    from test_agent import Model
    query = "Хочу переехать в США в безопасный город, где можно будет найти работу с хорошей ЗП и спокойно жить с семьей. Желательно потеплее, и чтобы рядом был национальный парк, куда можно выбираться на выходные. По аренде - не более 3к долларов, 2 спальни"
    s = Session()
    s.turn(db, query, Model(("search",{"patch":{"family":True}}),("search",{"patch":{"jobs":True}})))
    assert s.error == "invalid" and s.trace == ["retry","failed"]
    assert s.failed_query == query and not s.current
    s.turn(db, s.failed_query)
    assert not s.error
    r = s.snapshot(db)
    p = r["profile"]
    assert p["budget_usd"]==3000 and p["bedrooms"]==2
    assert {w["feature"] for w in p["preferences"]} == {"violent_rate","national_park_km","income_usd","unemployment_pct","jan_f"}
    assert not r["engines"] and r["ordered_ids"]
    assert all(db[k]["rent_2br"]<=3000 for k in r["ordered_ids"])
    if s.question:
        assert "ближайший нацпарк" not in Text("ru").response(s,db,r)
        s.select_priority()
        r = s.snapshot(db)
    assert "ближайший нацпарк" in Text("ru").response(s,db,r)


def test_methods_visible_in_app():
    from test_agent import app
    a = app()
    a.chat_input[0].set_value("2 спальни до 3к долларов, рядом национальный парк").run()
    assert not a.exception
    assert "числовой рейтинг" in a.session_state.history[-1][1]
    assert "эмбеддинги" not in a.session_state.history[-1][1]
    a.chat_input[0].set_value("Люблю природу").run()
    assert not a.exception
    summary = a.session_state.history[-1][1]
    assert "числовой рейтинг" in summary and ("эмбеддинги" in summary or "словарь" in summary)
    assert db["3651000"]["national_park_km"]>300


def test_alaska():
    alaska = {"0203000": "KEFJ", "0224230": "DENA", "0236400": "GLBA"}
    for query in ("Хочу жить на Аляске", "Only in Alaska"):
        s = Session()
        s.turn(db, query)
        assert s.current["state_code"] == "AK"
        assert set(s.snapshot(db)["ordered_ids"]) == set(alaska)
    assert {k: db[k]["park_code"] for k in alaska} == alaska
    assert all(db[k]["region"] == "West" and db[k]["violent_rate"] for k in alaska)
    assert db["0236400"]["pm25"] is None
    s.turn(db, "Сравни Анкоридж, Джуно и Фэрбанкс")
    assert s.status == "compare" and set(s.focus) == set(alaska)
    result = rank(db, {"state_code":"AK", "bedrooms":1, "budget_usd":1100})
    assert result["ordered_ids"] == ["0203000"]


def test_all_states_and_hawaii():
    from display import outlines
    states = outlines()["objects"]["states"]["geometries"]
    assert len(states) == 51
    assert {g["id"] for g in states} == {k[:2] for k in db}
    for text in ("Хочу жить на Гавайях", "Покажи Гавайи", "Only in Hawaii"):
        s = Session()
        s.turn(db, text)
        assert s.current["state_code"] == "HI"
        assert set(s.snapshot(db)["ordered_ids"]) == {"1571550", "1514650"}
    assert db["1571550"]["park_code"] == "HALE"
    assert db["1514650"]["park_code"] == "HAVO"
    assert db["1514650"]["violent_rate"] is None
    assert set(rank(db, {"state_code":"HI","beach":"ocean"})["ordered_ids"]) == {"1571550","1514650"}
