"""Проверки расширенного каталога, неполных данных и разрешения названий. Без сети."""

import json
from collections import Counter

import pytest

from core.agent import Agent
from core.catalog import ALIASES, BEACHES, CARDS, beach_for
from core.deepseek import DeepSeek, ServiceError
from core.places import resolve_city
from core.ranking import NeedsInput, rank
from ui.text import Text


def test_catalog_coverage(db):
    assert set(db) == set(ALIASES) == set(CARDS)
    assert len({c["state"] for c in db.values()}) == 51
    assert sum(c["is_cdp"] for c in db.values()) == 162
    for field in ("park_bike", "bike_network"):
        assert sum(c[field] is not None for c in db.values()) == 1074
    for key, city in db.items():
        assert resolve_city(db, city["label"]) == {key: city["label"]}
        assert -180 <= city["lon"] <= 180 and -90 <= city["lat"] <= 90
        assert city["tz"] and city["point_source"]
        assert all(c["url"].startswith("https://") and c["source"] for c in CARDS[key].values())
    assert sum(c.get("nearby", False) for t in CARDS.values() for c in t.values()) == 35


@pytest.mark.parametrize(
    "query, labels",
    [
        ("Портленд", ["Portland, ME", "Portland, OR"]),
        ("Портланд, штат Орегон", ["Portland, OR"]),
        ("Portland Maine", ["Portland, ME"]),
        ("Washington, D.C.", ["Washington, DC"]),
        (
            "Спрингфилд",
            ["Springfield, IL", "Springfield, MO", "Springfield, OH", "Springfield, VA"],
        ),
        ("Остин, Техас", ["Austin, TX"]),
        ("Anchorage", ["Anchorage, AK"]),
        ("Honolulu, HI", ["Honolulu, HI"]),
        ("New York, CA", []),
        ("Atlantis, XX", []),
        ("", []),
    ],
)
def test_lookup(db, query, labels):
    assert list(resolve_city(db, query).values()) == labels


def test_lookup_uses_one_batch_and_small_context(db, api):
    replies, requests = api
    pair = ["Chicago, IL", "Portland, ME"]
    keys = [next(iter(resolve_city(db, n))) for n in pair]
    replies.extend([("resolve_city", {"names": pair}), ("compare", {"places": keys})])
    agent = Agent(db)
    agent.turn("Compare Chicago and Portland, ME", DeepSeek("test"), "en")
    assert agent.trace == ["resolve_city", "compare"] and agent.focus == keys
    assert json.loads(requests[0]["messages"][1]["content"])["cities"] == {}
    result = requests[1]["messages"][-1]
    assert result["role"] == "tool" and json.loads(result["content"]) == dict(zip(keys, pair))
    assert "resolve_city" not in [t["function"]["name"] for t in requests[1]["tools"]]


def test_clarify_and_resume(db, api):
    replies, requests = api
    agent = Agent(db, {"bedrooms": 1, "budget_usd": 1400})
    before = agent.result
    replies.append(("resolve_city", {"names": ["Portland", "Tampa"]}))
    agent.turn("Compare Portland and Tampa", DeepSeek("test"), "en")
    assert agent.trace == ["resolve_city", "ask"] and agent.result is before
    assert agent.clarification.choices == ["Portland, ME", "Portland, OR"]
    names = ["Portland, ME", "Tampa"]
    keys = [next(iter(resolve_city(db, n))) for n in names]
    replies.extend([("resolve_city", {"names": names}), ("compare", {"places": keys})])
    agent.turn("Portland, ME", DeepSeek("test"), "en")
    assert agent.focus == keys and not agent.pending
    assert agent.profile == {"bedrooms": 1, "budget_usd": 1400}
    assert "Compare Portland and Tampa" in json.dumps(requests[1]["messages"])


def test_unknown_and_unseen_ids_cannot_change_results(db, api):
    replies, _ = api
    agent = Agent(db)
    before = agent.result
    replies.append(("resolve_city", {"names": ["Atlantis, XX"]}))
    agent.turn("Compare Atlantis, XX with Chicago", DeepSeek("test"), "en")
    assert agent.clarification.topic == "unknown" and "Atlantis" in Text("en").reply(agent)
    guessed = ("why_city", {"place": "1714000"})
    replies.extend([guessed, guessed])
    with pytest.raises(ServiceError, match="invalid"):
        agent.turn("Explain", DeepSeek("test"), "en")
    assert not agent.focus and agent.result is before


def test_beach_register_and_overlaps(db):
    assert set(BEACHES) <= db.keys()
    assert sum(len(v) > 1 for v in BEACHES.values()) == 11
    counts = Counter(k for sites in BEACHES.values() for k in sites)
    assert counts == {"ocean": 60, "bay": 59, "lake": 41, "river": 6}
    assert len(rank(db, {"beach": "any"}).ids) == 155
    for kind, n in counts.items():
        ids = rank(db, {"beach": kind}).ids
        assert len(ids) == n and all(beach_for(k, kind)["name"] for k in ids)
    seattle = "5363000"
    assert beach_for(seattle, "lake") != beach_for(seattle, "bay")
    assert not beach_for(seattle, "ocean")
    assert beach_for("1714000", "lake") and not beach_for("1714000", "ocean")


@pytest.mark.parametrize("field", ["park_bike", "bike_network"])
def test_missing_bna_is_unknown_not_zero(db, field):
    key = next(k for k, c in db.items() if c[field] is None)
    for rule in (
        dict(bounds=[dict(feature=field, lower=0)]),
        dict(preferences=[dict(feature=field, direction="min")]),
    ):
        result = rank(db, rule)
        assert len(result.ids) == 1074
        assert key not in result.ids and result.rows[key].score is None
        assert result.rows[key].violations[0].feature == "network"
    assert len(rank(db, dict(preferences=[dict(feature="bike_pct", direction="max")])).ids) == 1431
    with pytest.raises(NeedsInput, match="network"):
        rank(db, dict(similar=dict(reference=key, preserve=[field], cheaper_pct=None)))


def test_shift_crosses_midnight_only_in_some_places(db):
    result = rank(
        db, {"work": dict(zone="America/New_York", start="04:00", earliest_local="00:00")}
    )
    hawaii = next(iter(resolve_city(db, "Honolulu")))
    assert result.rows[hawaii].violations[0].side == "date"
    assert "1714000" in result.ids and hawaii not in result.ids
    assert "date" in Text("en").reason(result.rows[hawaii].violations[0])


def test_empty_interests_are_not_supported_criteria(api, db):
    replies, _ = api
    replies.append(
        (
            "search",
            {
                "patch": {
                    "interests": {"atmosphere": None, "social": None, "nature": None},
                    "unverified": ["schools"],
                }
            },
        )
    )
    agent = Agent(db)
    agent.turn("Только школы", DeepSeek("test"))
    assert not agent.current and agent.clarification.topic == "unsupported"


def test_clear_reference_never_leaks_into_patch(api, db):
    replies, _ = api
    replies.extend(
        [
            ("resolve_city", {"names": ["Seattle"]}),
            (
                "similar",
                {
                    "patch": {"clear_reference": True},
                    "reference": "5363000",
                    "preserve": ["population"],
                },
            ),
        ]
    )
    agent = Agent(db)
    agent.turn("Хочу как Сиэтл по населению", DeepSeek("test"))
    assert agent.profile["similar"]["reference"] == "5363000"
    assert "clear_reference" not in agent.profile


def test_search_can_lose_the_resolved_city(api, db):
    replies, requests = api
    replies.extend(
        [
            ("resolve_city", {"names": ["Chicago"]}),
            ("search", {"patch": {"preview": True}}),
            ("why_city", {"place": "1714000"}),
        ]
    )
    agent = Agent(db, {"bedrooms": 2, "budget_usd": 1400})
    agent.turn("Что поменять, чтобы Чикаго подошёл? Пока не применяй.", DeepSeek("test"))
    assert "why_city" in requests[2]["messages"][-1]["content"]
    assert agent.trace == ["resolve_city", "why_city"]
    assert agent.alternatives[0].patch == {"budget_usd": 1467}
    assert agent.current == {"bedrooms": 2, "budget_usd": 1400} and agent.preview is None


def test_named_exclusion_needs_no_review(api, db):
    replies, requests = api
    replies.extend(
        [
            ("resolve_city", {"names": ["Chicago"]}),
            ("search", {"patch": {"exclude": ["1714000"]}}),
        ]
    )
    agent = Agent(db)
    agent.turn("Исключи Чикаго", DeepSeek("test"))
    assert len(requests) == 2 and "1714000" not in agent.result.ids
