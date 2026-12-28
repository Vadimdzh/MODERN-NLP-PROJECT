"""Сценарии с известными ответами API. Качество самой LLM измеряется отдельно."""

import json

import pytest

from core.agent import Agent
from core.deepseek import CHECK_MIX, DeepSeek, ServiceError, review_hint, schema
from core.tools import Search, Similar
from ui.text import Text

CONFLICT = (
    "search",
    {
        "patch": {
            "preferences": [
                {"feature": "jan_f", "direction": "max"},
                {"feature": "transit_pct", "direction": "max"},
            ]
        }
    },
)


@pytest.mark.parametrize("language", ["ru", "en"])
def test_acceptance(language, api, cases, db):
    replies, requests = api
    agent = Agent(db)
    for name in ["T01", "T08", "T02", "T03", "T04"]:
        case = cases[name]
        if name in ("T03", "T08"):
            replies.append(("resolve_city", {"names": [db[case["args"]["place"]]["city"]]}))
        replies.append(name)
        agent.turn(case[language], DeepSeek("test"), language)
        assert [t for t in agent.trace if t != "resolve_city"][0] == case["tool"]
        assert json.loads(requests[-1]["messages"][1]["content"])["language"] == language
        if "eligible" in case["expected"]:
            assert len(agent.result.ids) == case["expected"]["eligible"]
        if "top" in case["expected"]:
            assert agent.result.ids[:3] == case["expected"]["top"]
        if name == "T03":
            assert "+$67" in Text(language).reply(agent)
        if name == "T08":
            assert list(agent.result.rows[agent.focus[0]].times) == ["06:00", "07:00"]
    assert agent.profile["budget_usd"] == 1400 and agent.current["budget_usd"] == 750
    assert agent.alternatives[0].patch == {"budget_usd": 751}
    agent.decide(False)
    assert len(agent.result.ids) == 535
    replies.append("T04")
    agent.turn(cases["T04"][language], DeepSeek("test"), language)
    agent.try_alternative(0)
    assert len(agent.result.ids) == 1 and agent.profile["budget_usd"] == 1400
    agent.decide(True)
    assert agent.profile["budget_usd"] == 751 and agent.preview is None


def test_clarify_compare_and_find_similar(db, cases, api):
    replies, requests = api
    replies.extend(
        [
            ("resolve_city", {"names": ["Portland"]}),
            ("resolve_city", {"names": ["Chicago", "Denver", "Pittsburgh"]}),
            "T06",
            ("resolve_city", {"names": ["San Francisco"]}),
            "T07",
        ]
    )
    agent = Agent(db)
    agent.turn(cases["T05"]["ru"], DeepSeek("test"))
    assert agent.clarification.topic == "city" and not agent.profile
    agent.turn(cases["T06"]["ru"], DeepSeek("test"))
    assert requests[1]["messages"][-3]["content"] == cases["T05"]["ru"]
    assert agent.focus == cases["T06"]["args"]["places"] and not agent.profile
    agent.turn(cases["T07"]["ru"], DeepSeek("test"))
    assert agent.result.profile.budget_usd == 1718
    assert "0667000" not in agent.result.ids and not agent.focus
    assert all(agent.result.rows[k].rent <= 1718 for k in agent.result.ids)
    replies.append(("search", {"patch": {}, "clear_reference": True}))
    agent.turn("Сними привязку к Сан-Франциско", DeepSeek("test"))
    assert "0667000" in agent.result.ids and agent.current == {"bedrooms": 1}


def test_similarity_replaces_old_goal_for_same_feature(db, api):
    replies, _ = api
    largest = (
        "search",
        {"patch": {"preferences": [{"feature": "population", "direction": "max"}]}},
    )
    seattle = ("similar", {"reference": "5363000", "preserve": ["population"], "patch": {}})
    lookup = ("resolve_city", {"names": ["Seattle"]})
    replies.extend([largest, lookup, seattle, lookup, seattle])
    agent = Agent(db)
    agent.turn("Самый большой город", DeepSeek("test"))
    assert db[agent.result.ids[0]]["city"] == "New York"
    fresh = Agent(db)
    for session in [agent, fresh]:
        session.turn("Теперь как Сиэтл по населению", DeepSeek("test"))
    assert agent.result.ids == fresh.result.ids
    assert db[agent.result.ids[0]]["city"] == "Denver"
    assert agent.result.profile.preferences[0].direction == "near"


@pytest.mark.parametrize("action", ["ask_priority", "finish"])
def test_model_decides_after_observation(api, db, action):
    replies, requests = api
    replies.extend([CONFLICT, (action, {})])
    agent = Agent(db)
    agent.turn("Тёплый январь и транспорт", DeepSeek("test"))
    assert agent.trace == ["search", action]
    assert {t["function"]["name"] for t in requests[1]["tools"]} == {"ask_priority", "finish"}
    last = requests[1]["messages"][-1]
    assert last["role"] == "tool" and last["tool_call_id"] == "tool-id"
    assert json.loads(last["content"])["top"] == agent.result.ids[:3]
    if action == "ask_priority":
        expected = agent.priority.top3[0]
        agent.select_priority(agent.priority.pair[0])
        assert agent.result.ids[:3] == expected
    assert not agent.priority


@pytest.mark.parametrize("status,code", [(401, "key"), (429, "rate"), (500, "api")])
def test_failure_mid_turn_preserves_previous_result(api, db, status, code):
    replies, requests = api
    replies.extend(["T01", CONFLICT, status])
    agent = Agent(db)
    agent.turn("Первый запрос", DeepSeek("test"))
    first = agent.result
    with pytest.raises(ServiceError, match=code) as error:
        agent.turn("Другой запрос", DeepSeek("test"))
    assert agent.result is first and agent.profile["budget_usd"] == 1400
    assert len(requests) == 3 and "provider details" not in str(error.value)


def test_no_key_or_invalid_tool_never_falls_back(api, db):
    replies, requests = api
    with pytest.raises(ServiceError, match="key"):
        DeepSeek(" ")
    agent = Agent(db)
    replies.extend([("sql", {}), ("why_city", {"place": "9999999"})])
    with pytest.raises(ServiceError, match="invalid"):
        agent.turn("Хочу велик, сказку, пляж, людей", DeepSeek("test"))
    assert len(requests) == 2 and not agent.profile
    replies.append(("bad", {}))
    with pytest.raises(ServiceError, match="limit"):
        agent.turn("Две спальни", DeepSeek("test", max_calls=1))
    assert len(requests) == 3 and not agent.profile


def test_honor_valid_tool_without_reparsing(api, db):
    replies, requests = api
    replies.extend(
        [("unknown", {}), ("ask", {"topic": "constraint", "question": "Уточните запрос"})]
    )
    agent = Agent(db)
    agent.turn("Сравни Чикаго и Денвер", DeepSeek("test"))
    assert len(requests) == 2 and agent.clarification.question == "Уточните запрос"
    assert not agent.focus and not agent.current


@pytest.mark.parametrize("tool", [Search, Similar])
def test_model_sees_only_supported_rent_fields(tool):
    params = schema(tool.__name__.lower(), tool)["function"]["parameters"]["properties"]
    fields = params["patch"]["properties"]
    assert {"budget_usd", "rent_under_usd"} <= fields.keys()
    assert "rent" not in fields["bounds"]["items"]["properties"]["feature"]["enum"]
    assert "rent" in fields["preferences"]["items"]["properties"]["feature"]["enum"]


def test_retry_points_to_rent_field_and_preserves_temperature(api, db):
    replies, requests = api
    temp = {"feature": "jan_f", "lower": 32}
    bad = {"bedrooms": 1, "bounds": [{"feature": "rent", "upper": 1800}, temp]}
    good = {"bedrooms": 1, "budget_usd": 1800, "bounds": [temp]}
    replies.extend([("search", {"patch": bad}), ("search", {"patch": good})])
    agent = Agent(db)
    agent.turn("До $1800 за одну спальню, январь от 0 °C", DeepSeek("test"))
    assert "budget_usd" in requests[1]["messages"][-1]["content"]
    assert agent.current == good
    assert set(agent.result.ids) == {
        key for key, city in db.items() if city["rent_1br"] <= 1800 and city["jan_f"] >= 32
    }


def test_one_word_reply_has_explicit_context(api, db):
    replies, requests = api
    replies.extend(
        [
            ("search", {"patch": {"budget_usd": 1650}}),
            ("search", {"patch": {"budget_usd": 1650, "bedrooms": 2}}),
            ("search", {"patch": {"budget_usd": 1450}}),
        ]
    )
    agent = Agent(db)
    for msg in ("Rent up to $1650", "Two", "Make it $1450"):
        agent.turn(msg, DeepSeek("test"), "en")
    contexts = [json.loads(r["messages"][1]["content"]) for r in requests]
    assert [c["awaiting"] for c in contexts] == [None, "bedrooms", None]
    assert requests[1]["messages"][-3]["content"] == "Rent up to $1650"
    assert agent.profile == {"bedrooms": 2, "budget_usd": 1450}
    assert "?" not in Text("en").reply(agent)


@pytest.mark.parametrize("topic", ["social", "atmosphere", "nature"])
def test_text_interest_in_numeric_goals_has_a_useful_retry(topic, db, api, monkeypatch):
    from core import semantic

    monkeypatch.setattr(semantic, "match", lambda *_: dict.fromkeys(db, 0.5))
    replies, requests = api
    phrase = {"social": "live jazz", "atmosphere": "historic houses", "nature": "pine forests"}[
        topic
    ]
    invalid = {"preferences": [{"feature": topic, "direction": "max"}]}
    fixed = {"interests": {topic: phrase}}
    replies.extend([("search", {"patch": invalid}), ("search", {"patch": fixed})])
    agent = Agent(db)
    agent.turn(phrase, DeepSeek("test"), "en")
    assert f"patch.interests.{topic}" in requests[1]["messages"][-1]["content"]
    assert "unverified" in requests[1]["messages"][-1]["content"]
    assert len(requests) == 2 and agent.profile == fixed


@pytest.mark.parametrize("nested", [False, True])
def test_optional_unsupported_wish_does_not_block_results(api, db, nested):
    replies, requests = api
    patch = {"preferences": [{"feature": "bike_pct", "direction": "max"}]}
    args = {"patch": patch.copy()}
    target = args["patch"] if nested else args
    target["unverified"] = ["school ratings"]
    replies.append(("search", args))
    agent = Agent(db)
    agent.turn("I commute by bike. Good schools would be a bonus.", DeepSeek("test"), "en")
    assert agent.trace == ["search"] and not agent.clarification
    assert agent.unverified == ["school ratings"]
    assert len(requests) == 1 and agent.profile == patch
    assert agent.result.ids[0] == max(db, key=lambda city: db[city]["bike_pct"])


def test_sole_unsupported_goal_requires_agent_clarification(api, db):
    replies, requests = api
    replies.append(("search", {"patch": {"unverified": ["schools"]}}))
    agent = Agent(db)
    agent.turn("Only great schools", DeepSeek("test"), "en")
    assert len(requests) == 1 and not agent.profile
    assert agent.trace == ["ask"] and agent.clarification.topic == "unsupported"
    assert "Matching cities" not in Text("en").reply(agent)


@pytest.mark.parametrize(
    "features,topics,review",
    [
        (["bike_network"], {"social": "общение", "atmosphere": "сказка"}, False),
        (["walk_pct"], {"atmosphere": "cozy"}, False),
        ([], {"atmosphere": "historic"}, True),
        ([], {"atmosphere": None}, False),
        (["population"], {"social": "знакомства"}, True),
        (["walk_pct"], {"nature": "лесные тропы"}, True),
        (["bike_network", "bike_pct"], None, True),
    ],
)
def test_review_risk_of_overlapping_or_missing_goals(features, topics, review):
    prefs = [{"feature": feature, "direction": "max"} for feature in features]
    call = Search(patch={"interests": topics, "preferences": prefs})
    assert bool(review_hint(call)) is review


def test_review_distinguishes_omitted_and_cleared_goals(cases):
    previous = Search(**cases["T01"]["args"]).patch.preferences
    assert review_hint(Search(patch={"bedrooms": 2}), previous) is None
    assert review_hint(Search(patch={"preferences": []}), previous)


def test_readings_without_the_underlying_interest_need_review():
    readings = {"topic": "atmosphere", "options": ["classic buildings", "modern skyline"]}
    call = Search(patch={"interests": None, "readings": readings})
    assert review_hint(call) == CHECK_MIX


def test_mixed_review_keeps_explicit_population_and_allows_priority(api, db, monkeypatch):
    from core import semantic

    monkeypatch.setattr(semantic, "match", lambda *_: dict.fromkeys(db, 0.5))
    replies, requests = api
    draft = (
        "search",
        {
            "patch": {
                "interests": {"social": "live music"},
                "preferences": [
                    {"feature": k, "direction": "max"} for k in ("population", "transit_pct")
                ],
            }
        },
    )
    replies.extend([draft, draft, ("finish", {})])
    agent = Agent(db)
    agent.turn("A big city, good transit and live music", DeepSeek("test"), "en")
    assert len(requests) == 3 and agent.trace == ["search", "finish"]
    assert "review" in requests[1]["messages"][-1]["content"]
    assert "by_priority" in requests[2]["messages"][-1]["content"]
    assert {p.feature for p in agent.result.profile.preferences} == {"population", "transit_pct"}


def test_review_can_confirm_a_real_rent_question(api, db):
    replies, requests = api
    ask = ("ask", {"topic": "bedrooms"})
    replies.extend([ask, ask])
    agent = Agent(db)
    agent.turn("Rent under $1700", DeepSeek("test"), "en")
    assert len(requests) == 2 and requests[0]["tools"] == requests[1]["tools"]
    assert agent.clarification.topic == "bedrooms" and not agent.profile


def test_failed_review_does_not_apply_the_draft(api, db, cases):
    replies, requests = api
    replies.extend([("search", {"patch": {"interests": {"social": "live music"}}}), 500])
    seed = cases["T01"]["args"]["patch"]
    agent = Agent(db, seed)
    original = agent.result
    with pytest.raises(ServiceError, match="api"):
        agent.turn("Also live music and bike paths", DeepSeek("test"), "en")
    assert len(requests) == 2 and agent.result is original
    assert agent.profile == seed and not agent.preview and not agent.pending


def test_review_respects_explicit_change_of_goals(api, db, cases):
    replies, requests = api
    patch = {"preferences": [{"feature": "jan_f", "direction": "max"}]}
    draft = ("search", {"patch": patch})
    replies.extend([draft, draft])
    seed = cases["T01"]["args"]["patch"]
    agent = Agent(db, seed)
    agent.turn("Replace transit with mild winters", DeepSeek("test"), "en")
    assert len(requests) == 2
    assert agent.profile == {**seed, **patch}


@pytest.mark.parametrize("change", [{}, {"interests": None}, {"interests": {"social": "dance"}}])
def test_reviewing_preferences_only_keeps_omitted_interests(api, db, cases, monkeypatch, change):
    from core import semantic

    monkeypatch.setattr(semantic, "match", lambda *_: dict.fromkeys(db, 0.5))
    replies, _ = api
    seed = cases["T01"]["args"]["patch"]
    interests = {"atmosphere": "canals", "social": "music"}
    extra = [{"feature": "walk_pct", "direction": "max", "weight": 1}]
    first = {"preferences": extra, "interests": interests}
    fixed = {"preferences": seed["preferences"] + extra, **change}
    replies.extend([("search", {"patch": first}), ("search", {"patch": fixed})])
    agent = Agent(db, seed)
    agent.turn("Also canals, music, and the option to walk to work", DeepSeek("test"), "en")
    assert agent.profile["interests"] == change.get("interests", interests)
    assert agent.profile["preferences"] == fixed["preferences"]
