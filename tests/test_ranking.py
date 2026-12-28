"""Независимые проверки фильтров, порядка и поиска по описаниям."""

import numpy as np
import pytest

from core import semantic
from core.agent import Agent
from core.catalog import BEACHES, CARDS
from core.decisions import relaxations
from core.deepseek import DeepSeek
from core.ranking import NeedsInput, rank, update
from core.tools import Search, validate_call


@pytest.mark.parametrize("feature", ["bike_pct", "bike_network", "park_bike"])
def test_cycling_metrics_are_distinct(feature, db):
    result = rank(db, {"preferences": [{"feature": feature, "direction": "max"}]})
    assert result.ids[0] == max(
        (k for k in db if db[k][feature] is not None), key=lambda k: db[k][feature]
    )
    assert result.rows[result.ids[0]].score == pytest.approx(100)


def test_catalog(db):
    assert set(db) == set(CARDS) and len(BEACHES) == 155
    for key, city in db.items():
        if city["bna_scope"] == "unknown":
            assert city["bike_network"] is None and city["park_bike"] is None
        else:
            assert 0 < city["bike_network"] <= 100 and 0 < city["park_bike"] <= 100
        assert set(CARDS[key]) == set(semantic.TOPICS)
        for card in CARDS[key].values():
            assert card["place"] and card["en"] and card["ru"]
        if key in BEACHES:
            assert all(r["url"].startswith("https://") for r in BEACHES[key].values())
    assert [k for k in db if db[k]["bna_scope"] == "boroughs"] == ["3651000"]
    matrix = semantic.vectors()
    assert matrix.shape == (1431, 3, 2, 384)
    assert np.allclose(np.linalg.norm(matrix, axis=-1), 1)


def test_exclusion_preserves_scores(db):
    state = {"preferences": [{"feature": "jan_f", "direction": "near", "target": 40}]}
    first = rank(db, state)
    next_result = rank(db, dict(state, exclude=[first.ids[0]]))
    assert first.ids[1:] == next_result.ids
    for k in next_result.ids:
        assert first.rows[k] == next_result.rows[k]


def test_target_outside_catalog_still_ranks_by_proximity(db):
    p = {"feature": "population", "direction": "near", "target": 20_000_000}
    result = rank(db, {"preferences": [p]})
    assert result.ids[0] == max(db, key=lambda k: db[k]["population"])
    assert min(result.rows[k].score for k in db) >= 0


def test_empty_search_returns_verified_alternatives(db):
    state = {
        "bounds": [
            {"feature": "hot_days", "upper": 0},
            {"feature": "population", "lower": 20000000},
        ]
    }
    first = rank(db, state)
    assert not first.ids
    options = relaxations(db, state, first)
    assert 1 <= len(options) <= 3
    for option in options:
        assert len(rank(db, {**state, **option.patch}).ids) == option.count > 0
    assert state["bounds"][1]["lower"] == 20000000


def test_patch_changes_only_named_fields():
    state = {"budget_usd": 1800, "bedrooms": 1, "interests": {"social": "jazz", "nature": "lakes"}}
    tool = Search.model_validate({"patch": {"budget_usd": None, "interests": {"social": None}}})
    new = update(state, tool)
    assert new["budget_usd"] is None and new["interests"]["social"] is None
    assert new["bedrooms"] == 1 and new["interests"]["nature"] == "lakes"
    assert state["interests"]["social"] == "jazz"


def test_strict_rent_normalized_once_and_can_be_relaxed(db):
    tool = Search.model_validate({"patch": {"bedrooms": 1, "rent_under_usd": 392}})
    state = update({}, tool)
    assert state == {"bedrooms": 1, "budget_usd": 391}
    result = rank(db, state)
    assert result.ids == []
    option = relaxations(db, state, result)[0].patch
    assert option == {"budget_usd": 392}
    assert [db[k]["city"] for k in rank(db, {**state, **option}).ids] == ["Warren"]
    assert update(state, Search(patch={"budget_usd": None}))["budget_usd"] is None


@pytest.mark.parametrize("inclusive,strict,want", [(1800, 1800, 1799), (1200, 1400, 1200)])
def test_two_rent_limits_take_the_tighter_one(inclusive, strict, want):
    call = Search(patch={"budget_usd": inclusive, "rent_under_usd": strict})
    assert update({}, call) == {"budget_usd": want}


@pytest.mark.parametrize(
    "patch",
    [
        {"budget_usd": 0},
        {"budget_usd": "1500"},
        {"rent_under_usd": 0},
        {"rent_under_usd": "1000"},
        {"bounds": [{"feature": "rent", "upper": 1000}]},
        {"unverified": ["   "]},
        {"unverified": ["one"] * 6},
        {"bedrooms": 3},
        {"bounds": [{"feature": "population", "lower": 100, "upper": 50}]},
        {"bounds": [{"feature": "bike_pct", "upper": 110}]},
        {"work": {"zone": "invalid", "start": "09:00", "earliest_local": "07:00"}},
        {"work": {"zone": "UTC", "start": "25:00", "earliest_local": "07:00"}},
        {"exclude": ["0000000"]},
        {"preferences": [{"feature": "population", "direction": "near"}]},
        {"preferences": [{"feature": "rent", "direction": "max", "weight": 4}]},
        {"preferences": [{"feature": "tax", "direction": "min"}]},
    ],
)
def test_bad_input_rejected(patch, db):
    with pytest.raises(ValueError):
        validate_call("search", {"patch": patch}, db)


def test_ambiguous_time_and_missing_bedrooms(db):
    with pytest.raises(NeedsInput, match="work"):
        rank(
            db, {"work": {"zone": "America/New_York", "start": "02:30", "earliest_local": "01:00"}}
        )
    with pytest.raises(NeedsInput, match="bedrooms"):
        rank(db, {"budget_usd": 1600})


def test_missing_weights_do_not_silently_change_method(api, db, monkeypatch, tmp_path):
    monkeypatch.setattr(semantic, "MODEL", tmp_path)
    semantic.runtime.cache_clear()
    replies, _ = api
    draft = ("search", {"patch": {"interests": {"nature": "mountain walks"}}})
    replies.extend(["T01", draft, draft])
    agent = Agent(db)
    agent.turn("Поиск", DeepSeek("test"))
    with pytest.raises(semantic.ModelUnavailable, match="fetch_semantic"):
        agent.turn("Хочу гулять в горах", DeepSeek("test"))
    assert len(agent.result.ids) == 762 and "interests" not in agent.current


@pytest.mark.skipif(not (semantic.MODEL / "model.onnx").is_file(), reason="Install E5 weights")
def test_mixed_request_with_e5(api, db):
    replies, _ = api
    replies.append(
        (
            "search",
            {
                "patch": {
                    "beach": "any",
                    "interests": {"atmosphere": "сказку", "social": "людей"},
                    "preferences": [{"feature": "bike_network", "direction": "max"}],
                }
            },
        )
    )
    replies.insert(
        0,
        (
            "search",
            {
                "patch": {
                    "beach": "any",
                    "interests": {"atmosphere": "сказку", "social": "людей"},
                    "preferences": [{"feature": "population", "direction": "max"}],
                }
            },
        ),
    )
    agent = Agent(db)
    replies.append(("ask_meaning", {}))
    agent.turn("Хочу велик, сказку, пляж, людей", DeepSeek("test"))
    assert agent.meaning == "beach" and agent.study.total == 15
    assert set(agent.result.ids) == {k for k in BEACHES if db[k]["bike_network"] is not None}
    for k in agent.result.ids:
        row = agent.result.rows[k]
        assert set(row.contributions) == {"atmosphere", "social", "bike_network"}
        assert 0 <= row.score <= 100
    scores = semantic.match("social", "A night at the symphony")
    assert max(scores, key=scores.get) == "2507000"
