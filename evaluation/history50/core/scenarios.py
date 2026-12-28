"""Меняем только неоднозначные пожелания, пересчитываем каждый вариант на каталоге."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations, product
from statistics import mean

from .decisions import prefer, priority_question
from .ranking import rank

BIKES = ("bike_network", "bike_pct", "park_bike")
SHORES = ("any", "ocean", "lake", "bay", "river")


@dataclass
class Study:
    total: int = 0
    hits: Counter = field(default_factory=Counter)
    robust: str | None = None
    options: dict = field(default_factory=dict)
    impact: dict = field(default_factory=dict)

    @property
    def question(self):
        return max(self.impact, key=self.impact.get, default=None)


def vary(state, topic, value):
    """Тот же переход используется при моделировании и при клике пользователя."""
    if topic == "beach":
        return dict(state, beach=value)
    if topic == "cycling":
        prefs = [
            dict(p, feature=value) if p["feature"] == "bike_network" else p
            for p in state["preferences"]
        ]
        return dict(state, preferences=prefs)
    return dict(state, interests={**state["interests"], topic: value})


def dimensions(db, state, answered, readings):
    axes = {}
    if state.get("beach") == "any" and "beach" not in answered:
        axes["beach"] = SHORES
    bikes = [p for p in state.get("preferences", []) if p["feature"] in BIKES]
    if (
        len(bikes) == 1
        and bikes[0]["feature"] == "bike_network"
        and bikes[0]["direction"] == "max"
        and "cycling" not in answered
    ):
        axes["cycling"] = BIKES
    if readings and readings.topic not in answered:
        phrase = (state.get("interests") or {}).get(readings.topic)
        if phrase:
            axes[readings.topic] = tuple(dict.fromkeys([phrase, *readings.options]))
    priority = priority_question(db, state, answered, include_stable=True)
    if priority:
        # Сначала меняем веса, затем заменяем общее пожелание о велосипеде.
        axes = {"priority": ("equal", *priority.pair), **axes}
    return axes


def influence(tops, axis):
    """Сравниваем только пары с одинаковыми ответами на все остальные вопросы."""
    groups = defaultdict(list)
    for choices, top in tops.items():
        groups[choices[:axis] + choices[axis + 1 :]].append(top)
    changes = []
    for group in groups.values():
        for left, right in combinations(group, 2):
            replaced = max(len(left), len(right)) - len(set(left) & set(right))
            changes.append((left[0] != right[0], replaced))
    if not any(leader or count >= 2 for leader, count in changes):
        return 0
    return mean((int(leader) + count / 3) / 2 for leader, count in changes)


def explore(db, state, answered=(), readings=None):
    """Один набор выдач для выбора вопроса и подсчёта устойчивости."""
    axes = dimensions(db, state, answered, readings)
    study = Study()
    if not axes:
        return study

    defaults = tuple(values[0] for values in axes.values())
    tops = {}
    firsts = Counter()
    for choices in product(*axes.values()):
        candidate = state
        for i, topic in enumerate(axes):
            value = choices[i]
            if value == defaults[i]:
                continue
            if topic == "priority":
                _, a, b = axes[topic]
                candidate = prefer(candidate, value, b if value == a else a)
            else:
                candidate = vary(candidate, topic, value)
        top = rank(db, candidate).ids[:3]
        if top:
            tops[choices] = top
            study.hits.update(top)
            firsts[top[0]] += 1

    study.total = len(tops)
    if study.total < 2:
        return study
    # При равенстве частот выбираем чаще лидирующий город, затем первый встреченный.
    study.robust = max(study.hits, key=lambda k: (study.hits[k], firsts[k]))
    for i, (topic, values) in enumerate(axes.items()):
        options = {}
        for value in values:
            key = defaults[:i] + (value,) + defaults[i + 1 :]
            if key in tops:
                options[value] = tops[key]
        if len(options) < 2:
            continue
        study.options[topic] = options
        score = influence(tops, i)
        if score and len({tuple(top) for top in options.values()}) > 1:
            study.impact[topic] = score
    return study
