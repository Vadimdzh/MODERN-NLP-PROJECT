"""Проверки выбора вопроса и заявленных последствий. Сеть не используется."""

from collections import Counter
from copy import deepcopy
from itertools import product

import pytest

from core import semantic
from core.agent import Agent
from core.catalog import BEACHES
from core.decisions import relaxations, tradeoffs
from core.deepseek import DeepSeek, ServiceError
from core.ranking import rank
from core.scenarios import BIKES, SHORES, explore, influence
from evaluation import adaptive, dialogs
from ui.text import Text


def test_city_counts_in_search_and_preview():
    ru, en = Text("ru"), Text("en")
    assert [ru.city_count(n) for n in (1, 12, 21, 34, 50)] == [
        "1 город",
        "12 городов",
        "21 город",
        "34 города",
        "50 городов",
    ]
    assert en.city_count(1) == "1 city" and en.city_count(2) == "2 cities"


def cyclist(cap=None):
    state = {"beach": "any", "preferences": [{"feature": "bike_network", "direction": "max"}]}
    if cap:
        state.update(bedrooms=1, budget_usd=cap)
    return state


@pytest.mark.parametrize("cap", [None, 1400, 900])
def test_scenario_counts_against_full_enumeration(db, cap):
    state = cyclist(cap)
    original = deepcopy(state)
    study = explore(db, state)
    counts, leads = Counter(), Counter()
    for beach, bike in product(SHORES, BIKES):
        variant = deepcopy(state)
        variant["beach"] = beach
        variant["preferences"][0]["feature"] = bike
        ids = rank(db, variant).ids
        if ids:
            counts.update(ids[:3])
            leads[ids[0]] += 1
    assert study.total == sum(leads.values())
    assert study.hits == counts
    if counts:
        assert study.question == "beach"
        assert counts[study.robust] == max(counts.values())
        if cap:
            assert all(db[k]["rent_1br"] <= cap for k in study.hits)
    else:
        assert not study.question and not study.robust
    assert state == original


def test_identical_lists_do_not_trigger_a_question():
    assert influence({(1,): ["a", "b", "c"], (2,): ["a", "c", "b"]}, 0) == 0
    assert influence({(1,): ["a"], (2,): ["b"]}, 0) > 0


@pytest.mark.parametrize("decision", ["ask_meaning", "finish"])
def test_model_sees_evidence_and_decides(api, db, decision):
    replies, requests = api
    replies.extend([("search", {"patch": cyclist()}), (decision, {})])
    agent = Agent(db)
    agent.turn("Beach and bikes", DeepSeek("test"), "en")
    assert [r["function"]["name"] for r in requests[-1]["tools"]] == ["ask_meaning", "finish"]
    assert requests[-1]["messages"][-1]["role"] == "tool"
    assert "by_meaning" in requests[-1]["messages"][-1]["content"]
    assert agent.trace == ["search", decision]
    if decision == "ask_meaning":
        top = agent.study.options["beach"]["lake"]
        with pytest.raises(ValueError):
            agent.select_meaning("invalid")
        agent.select_meaning("lake")
        assert agent.current["beach"] == "lake" and top == agent.result.ids[:3]
        assert agent.study.total == 3
    assert not agent.meaning and len(requests) == 2


def test_optional_followup_failure_is_atomic(api, db):
    replies, _ = api
    replies.extend([("search", {"patch": cyclist()}), 500])
    agent = Agent(db, {"bedrooms": 1, "budget_usd": 1400})
    before = deepcopy(agent.current)
    with pytest.raises(ServiceError):
        agent.turn("пляж", DeepSeek("test"))
    assert agent.current == before and not agent.meaning


@pytest.mark.parametrize("nested", [True, False])
def test_semantic_alternatives_preserve_other_interests(api, db, monkeypatch, nested):
    labels = {"архитектура": 0, "башни": 1, "коттеджи": 2, "джаз": 3}

    def match(topic, phrase):
        return {k: float(i == labels[phrase]) for i, k in enumerate(db)}

    monkeypatch.setattr(semantic, "match", match)
    replies, _ = api
    patch = dict(interests=dict(atmosphere="архитектура", social="джаз"))
    readings = dict(topic="atmosphere", options=["башни", "коттеджи"])
    args = {"patch": patch}
    (patch if nested else args)["readings"] = readings
    replies.extend([("search", args), ("search", args), ("ask_meaning", {})])
    agent = Agent(db)
    agent.turn("архитектура и джаз", DeepSeek("test"))
    assert agent.meaning == "atmosphere" and agent.study.total == 3
    agent.select_meaning("башни")
    assert agent.profile["interests"] == dict(atmosphere="башни", social="джаз")


@pytest.mark.parametrize("ident", ["F1", "F2", "F3", "F4"])
def test_verified_counterfactual_without_overwriting_profile(api, db, ident):
    case = adaptive.tasks()[ident]
    e = case["expected"]
    replies, requests = api
    if "target" in e:
        replies.append(("resolve_city", {"names": ["Chicago"]}))
    replies.append(
        ("why_city", {"place": e["target"]})
        if "target" in e
        else ("tradeoffs", {"more": e.get("more", 0)})
    )
    agent = Agent(db, deepcopy(case["seed"]))
    agent.turn(case["ru"], DeepSeek("test"))
    state = {**dialogs.snapshot(agent), **adaptive.evidence(agent)}
    assert not adaptive.grade(db, state, case)
    for lang in ["ru", "en"]:
        assert str(e["eligible"]) in Text(lang).reply(agent)
    agent.try_alternative(0)
    assert agent.profile == case["seed"] and len(agent.result.ids) == e["eligible"]
    if "more" in e:
        cheaper = rank(db, dict(agent.current, budget_usd=e["cap"] - 1))
        assert len(cheaper.ids) < len(state["ids"]) + e["more"]
    if "target" in e:
        assert agent.result.ids[0] == e["target"]
    agent.decide(False)
    assert agent.current == case["seed"] and len(requests) == 1 + ("target" in e)


def test_minimum_rent_against_catalog_prices(db):
    """По обе стороны найденного порога считаем города напрямую по таблице."""
    for beds, beach, cap in product(
        (1, 2), (None, *SHORES), (700, 1000, 1200, 1400, 1750, 2500, 9000)
    ):
        state = dict(bedrooms=beds, beach=beach, budget_usd=cap)
        before = rank(db, state)
        prices = [
            city[f"rent_{beds}br"]
            for key, city in db.items()
            if not beach or (key in BEACHES and (beach == "any" or beach in BEACHES[key]))
        ]
        assert len(before.ids) == sum(v <= cap for v in prices)
        for extra in (1, 2, 5, 50):
            options = tradeoffs(db, state, before, extra)
            target = len(before.ids) + extra
            if target > len(prices):
                assert not options
                continue
            (option,) = options
            limit = option.patch["budget_usd"]
            assert sum(v < limit for v in prices) < target <= option.count
            assert option.count == sum(v <= limit for v in prices)


def test_impossible_extra_cities_excluded_targets_and_ties(db):
    p = {"bedrooms": 1, "budget_usd": 9000, "exclude": ["1714000"]}
    r = rank(db, p)
    assert not tradeoffs(db, p, r, 50)
    assert not tradeoffs(db, {}, rank(db, {}), 1)
    assert not relaxations(db, p, r, "1714000")
    tied = {k: dict(db[k]) for k in sorted(db)[:5]}
    for c in tied.values():
        c["rent_1br"] = 2000
    for k in sorted(tied)[:2]:
        tied[k]["rent_1br"] = 1001
    p = {"bedrooms": 1, "budget_usd": 1000}
    old = rank(tied, p)
    change = tradeoffs(tied, p, old, 1)[0]
    assert change.patch == {"budget_usd": 1001} and change.count == len(old.ids) + 2


def test_rank_improvement_is_verified(db):
    state = {"preferences": [dict(feature=f, direction="max") for f in ("transit_pct", "jan_f")]}
    r = rank(db, state)
    target = next(k for k in db if db[k]["city"] == "Miami")
    opt = relaxations(db, state, r, target)[0]
    new = rank(db, {**state, **opt.patch})
    assert new.ids.index(target) + 1 == opt.position < r.ids.index(target) + 1
    assert set(r.ids) == set(new.ids)


def test_nested_preview_is_temporary_and_does_not_change_source(api, db):
    replies, requests = api
    source = adaptive.tasks()["F5"]["seed"]
    agent = Agent(db, deepcopy(source))
    replies.append(("search", {"patch": {"preview": True, "beach": None}}))
    agent.turn("What if I drop the beach?", DeepSeek("test"), "en")
    assert len(requests) == 1 and len(agent.result.ids) == 882
    assert agent.profile == source and "preview" not in agent.current
    agent.decide(False)
    assert len(agent.result.ids) == 19


@pytest.mark.parametrize(
    "wish", [{"beach": "ocean"}, {"preferences": [dict(feature="bike_network", direction="max")]}]
)
def test_overlap_review_can_preserve_a_real_landscape_wish(db, api, monkeypatch, wish):
    replies, requests = api
    monkeypatch.setattr(semantic, "match", lambda *_: dict.fromkeys(db, 0.5))
    call = ("search", {"patch": {**wish, "interests": {"nature": "mountain trails"}}})
    replies.extend([call, call, ("finish", {})])
    agent = Agent(db)
    agent.turn("Also keep mountain trails", DeepSeek("test"), "en")
    assert "separate landscape" in requests[1]["messages"][-1]["content"]
    assert agent.profile["interests"]["nature"] == "mountain trails"
