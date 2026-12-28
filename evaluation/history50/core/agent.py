"""Один агент на диалог. Каждая реплика начинается с выбора инструмента DeepSeek."""

import json
from dataclasses import dataclass, field

from .decisions import Alternative, Priority, prefer, relaxations, tradeoffs
from .deepseek import SYSTEM, DeepSeek, observe
from .ranking import NeedsInput, Ranking, rank, update
from .scenarios import Study, explore, vary
from .tools import FOLLOW_UP, MEANING, TOOLS, Ask, Compare, Tradeoffs, WhyCity


@dataclass
class Agent:
    db: dict
    profile: dict = field(default_factory=dict)
    preview: dict | None = None
    focus: list[str] = field(default_factory=list)
    clarification: Ask | None = None
    priority: Priority | None = None
    meaning: str | None = None
    study: Study = field(default_factory=Study)
    requested_more: int = 0
    answered: set = field(default_factory=set)
    pending: list = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)
    result: Ranking = field(init=False)
    alternatives: list[Alternative] = field(default_factory=list)

    def __post_init__(self):
        self.refresh()

    @property
    def current(self):
        return self.profile if self.preview is None else self.preview

    def turn(self, text: str, model: DeepSeek, language: str = "ru") -> None:
        """Выполняем один ход. При ошибке API остаёмся на предыдущем результате."""
        context = dict(
            language=language,
            cities={k: c["label"] for k, c in self.db.items()},
            profile=self.current,
            preview=self.preview is not None,
            focused=self.focus,
            last_top=self.result.ids[:3] if self.current else [],
            awaiting=self.clarification.topic if self.clarification else None,
            priority=self.priority.pair if self.priority else None,
        )
        if self.meaning:
            context["choosing"] = {self.meaning: list(self.study.options[self.meaning])}
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            *self.pending,
            {"role": "user", "content": text},
        ]
        name, tool, call = model.choose(
            messages, TOOLS, self.db, previous=self.result.profile.preferences
        )
        if isinstance(tool, Ask):
            self.ask(text, tool)
            return
        if isinstance(tool, (Compare, WhyCity, Tradeoffs)):
            self.clear_questions()
            self.trace = [name]
            self.focus, self.alternatives = [], []
            if isinstance(tool, Compare):
                self.focus = tool.places
            elif isinstance(tool, WhyCity):
                self.focus = [tool.place]
                self.alternatives = relaxations(self.db, self.current, self.result, tool.place)
            else:
                self.requested_more = tool.more
                self.alternatives = tradeoffs(self.db, self.current, self.result, tool.more)
            return

        # Поиск и поиск похожих городов работают с копией профиля до конца хода.
        candidate = update(self.current, tool)
        if tool.unverified and not any(candidate.values()):
            self.ask(text, Ask(topic="unsupported"))
            return
        try:
            result = rank(self.db, candidate)
        except NeedsInput as error:
            self.ask(text, Ask(topic=str(error)))
            return

        # До конца всех вызовов работаем с копиями. Ошибка API не портит сессию.
        answered = self.answered.copy()
        if self.meaning:
            answered.add(self.meaning)
        study = explore(self.db, candidate, answered, tool.readings) if result.ids else Study()
        topic = study.question
        trace = [name]
        priority = meaning = None
        if topic:
            options = study.options[topic].copy()
            if topic == "priority":
                options.pop("equal")
                observation = dict(top=result.ids[:3], by_priority=options)
                allowed = FOLLOW_UP
            else:
                observation = dict(top=result.ids[:3], topic=topic, by_meaning=options)
                allowed = MEANING
            observe(messages, call, json.dumps(observation, ensure_ascii=False))
            decision, _, _ = model.choose(messages, allowed, self.db)
            trace.append(decision)
            if decision == "ask_priority":
                priority = Priority(tuple(options), tuple(options.values()))
            if decision == "ask_meaning":
                meaning = topic

        self.store(candidate, tool.preview)
        self.clear_questions()
        if self.preview is None:
            self.answered = answered
        self.priority, self.meaning = priority, meaning
        self.focus = []
        self.unverified = tool.unverified
        self.trace = trace
        self.refresh(result, study)

    def store(self, candidate, preview=False):
        if preview or self.preview is not None:
            self.preview = candidate
        else:
            self.profile = candidate

    def refresh(self, result=None, study=None):
        self.result = result or rank(self.db, self.current)
        self.study = study or (
            explore(self.db, self.current, self.answered) if self.result.ids else Study()
        )
        self.alternatives = relaxations(self.db, self.current, self.result)
        if not self.result.ids:
            self.trace.append("relaxations")

    def ask(self, text, tool):
        self.unverified = []
        self.meaning = None
        self.alternatives = []
        self.clarification = tool
        self.priority = None
        self.trace = ["ask"]
        self.pending.extend(
            [
                {"role": "user", "content": text},
                {"role": "assistant", "content": tool.question or tool.topic},
            ]
        )
        self.pending = self.pending[-6:]

    def clear_questions(self):
        self.unverified = []
        self.pending.clear()
        self.clarification = self.priority = self.meaning = None

    def select_meaning(self, value=None):
        topic = self.meaning
        if not topic or (value is not None and value not in self.study.options[topic]):
            raise ValueError("Unknown interpretation")
        if value is not None:
            self.store(vary(self.current, topic, value))
        if self.preview is None:
            self.answered.add(topic)
        self.clear_questions()
        self.trace = ["choose_meaning" if value is not None else "skip"]
        self.refresh()

    def select_priority(self, winner=None):
        pair = self.priority.pair
        if winner in pair:
            loser = next(item for item in pair if item != winner)
            self.store(prefer(self.current, winner, loser))
        if self.preview is None:
            self.answered.add(pair)
        self.clear_questions()
        self.trace = ["prioritize" if winner else "skip"]
        self.refresh()

    def try_alternative(self, index):
        self.preview = {**self.current, **self.alternatives[index].patch}
        self.trace = ["preview"]
        self.focus = []
        self.clear_questions()
        self.refresh()

    def decide(self, apply):
        if apply and self.preview is not None:
            self.profile = self.preview
        self.preview = None
        self.focus = []
        self.clear_questions()
        self.trace = ["apply" if apply else "cancel"]
        self.refresh()
