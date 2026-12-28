"""Streamlit хранит один экземпляр Agent на вкладку. Запуск из корня проекта."""

import os
from html import escape
from pathlib import Path
from time import perf_counter

import httpx
import streamlit as st

from core.agent import Agent
from core.catalog import ROOT, load_catalog
from core.deepseek import DeepSeek, ServiceError
from core.ranking import rank
from core.semantic import ModelUnavailable
from ui.results import show_results
from ui.text import ERRORS, QUESTIONS, Text


def configured_key():
    if os.getenv("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"].strip()
    if any((root / ".streamlit/secrets.toml").exists() for root in (ROOT, Path.home())):
        return str(st.secrets.get("DEEPSEEK_API_KEY", "")).strip()
    return ""


def submit(text):
    started = perf_counter()
    try:
        with st.spinner(t("Проверяю условия…", "Checking criteria…")):
            if "http" not in ss:
                ss.http = httpx.Client(limits=httpx.Limits(keepalive_expiry=120))
            model = DeepSeek(key, http_client=ss.http)
            agent.turn(text, model, t.lang)
    except ServiceError as error:
        ss.retry = text
        st.error(t(*ERRORS[str(error)]) + t(" Профиль сохранён.", " Profile unchanged."))
        return
    except ModelUnavailable as error:
        st.error(t("Для поиска по описаниям выполните ", "For semantic search run ") + f"`{error}`")
        return
    elapsed = perf_counter() - started
    ss.stats = f"DeepSeek × {model.calls} · {model.tokens} tokens · {elapsed:.2f} s"
    answer = t.reply(agent)
    if agent.unverified:
        answer += "\n" + t("Не учтено · ", "Not evaluated · ") + ", ".join(agent.unverified)
    ss.dialog.append((text, answer))
    ss.pop("retry", None)
    st.rerun()


def action_button(label, action, *args, key=None, width="stretch"):
    """Пользователь подтвердил готовое действие. Новый запрос к API не нужен."""
    if st.button(label, key=key, width=width):
        action(*args)
        ss.pop("retry", None)
        ss.dialog.append((label, t.reply(agent)))
        st.rerun()


def preview_changes():
    before, after = rank(agent.db, agent.profile).ids, agent.result.ids
    st.info(t("Пробный расчёт · ", "Preview · ") + f"{len(before)} → " + t.city_count(len(after)))
    if before[:3] == after[:3]:
        st.caption(t("Лидеры остались прежними.", "The top results are unchanged."))
    else:
        for label, top in [(t("Было", "Before"), before), (t("Стало", "After"), after)]:
            names = " · ".join(agent.db[k]["label"] for k in top[:3])
            st.caption(f"{label} · " + (names or "—"))
    for label, group, other in [
        (t("Добавились", "Added"), after, before),
        (t("Выбыли", "Removed"), before, after),
    ]:
        unchanged = set(other)
        cities = [agent.db[k]["label"] for k in group if k not in unchanged]
        if cities:
            extra = f" (+{len(cities)-5})" if len(cities) > 5 else ""
            st.caption(label + " · " + " · ".join(cities[:5]) + extra)
    apply, cancel = st.columns(2)
    with apply:
        action_button(t("Применить", "Apply"), agent.decide, True)
    with cancel:
        action_button(t("Отмена", "Cancel"), agent.decide, False)


def actions():
    if agent.preview is not None:
        preview_changes()
    if agent.clarification:
        for i, choice in enumerate(agent.clarification.choices):
            if st.button(choice, key=f"choice{i}", disabled=not key):
                submit(choice)
        return
    if agent.meaning:
        topic = agent.meaning
        st.markdown("**" + t(*QUESTIONS[topic]) + "**")
        options = agent.study.options[topic]
        leaders = {ids[0] for ids in options.values()}
        if len(leaders) > 1 and topic in ("beach", "cycling"):
            examples = [
                f"{t.choice(topic, v)} → {agent.db[ids[0]]['label']}" for v, ids in options.items()
            ]
            st.caption(t("Лидеры", "Top cities") + " · " + " · ".join(examples))
        else:
            st.caption(t("Ответ изменит первую тройку.", "Your choice changes the top three."))
        with st.container(horizontal=True, gap="small"):
            for i, value in enumerate(options):
                label = t.choice(topic, value)
                action_button(
                    label, agent.select_meaning, value, key=f"choice-{topic}-{i}", width="content"
                )
            if topic != "beach":
                action_button(t("Пропустить", "Skip"), agent.select_meaning, width="content")
    if agent.priority:
        st.write(t("Что для вас важнее?", "Which matters more?"))
        for feature, cities in zip(agent.priority.pair, agent.priority.top3):
            label = t.label(feature) + " → " + " · ".join(agent.db[k]["label"] for k in cities)
            action_button(label, agent.select_priority, feature)
        action_button(t("Пропустить", "Skip"), agent.select_priority)
    for i, option in enumerate(agent.alternatives):
        label = t("Проверить · ", "Preview · ") + t.effect(option)
        action_button(label, agent.try_alternative, i, key=f"alt{i}")


def conversation():
    if not ss.dialog:
        st.html(
            '<div class="hero">'
            + t("Куда переехать<br>в США?", "Where to live<br>in the US?")
            + '</div><div class="dek">'
            + t(
                "Сравню 1 431 город и населённый пункт. Расскажите, сколько хотите платить за жильё и как любите проводить выходные.",
                "Choose from 1,431 US cities and communities. Tell me your rent budget and what you like to do on weekends.",
            )
            + "</div>"
        )
        examples = [
            t(
                "Хочу велик, сказку, пляж, людей",
                "Bikes, storybook streets, a beach and a social life",
            ),
            t(
                "Одна спальня до $1400. Важнее всего общественный транспорт.",
                "One bedroom up to $1,400. Public transit matters most.",
            ),
            t("Сравни Чикаго и Портленд", "Compare Chicago and Portland"),
        ]
        with st.container(key="examples"):
            for example in examples:
                if st.button(example, disabled=not key, width="stretch"):
                    submit(example)
    else:
        with st.container(
            height="content" if len(ss.dialog) <= 2 else 250, autoscroll=True, border=False
        ):
            entries = "".join(
                f'<div class="note-user">{escape(q)}</div><div class="note-agent"><b>CityMatch</b>{escape(a)}</div>'
                for q, a in ss.dialog[-20:]
            )
            st.html(f'<div class="chatlog">{entries}</div>')
        items = "".join(f"<span>{escape(item)}</span>" for item in t.conditions(agent))
        if items:
            st.html(f'<div class="chips">{items}</div>')
        actions()

    if not key:
        st.info(
            t(
                "Введите ключ в меню DeepSeek, чтобы начать диалог.",
                "Enter a key under DeepSeek to start a conversation.",
            )
        )
    text = st.chat_input(
        t("Что важно при переезде?", "What matters to you?"), disabled=not key, max_chars=1500
    )
    if text and text.strip() and key:
        submit(text.strip())
    if (
        agent.current
        and not any((agent.clarification, agent.meaning, agent.priority, agent.alternatives))
        and agent.preview is None
    ):
        if agent.result.profile.budget_usd:
            st.caption(
                t(
                    "Например, «На сколько поднять бюджет для ещё двух городов?»",
                    "Try “How much extra rent would add two cities?”",
                )
            )
        elif agent.result.profile.beach or agent.result.profile.bounds:
            st.caption(
                t(
                    "Например, «Какой фильтр сильнее всего ограничивает выбор?»",
                    "Try “Which filter limits my choices most?”",
                )
            )
    if ss.get("retry") and st.button(t("Повторить запрос", "Retry last request"), disabled=not key):
        submit(ss.retry)
    if ss.dialog:
        with st.expander(t("Ход агента", "Agent activity")):
            st.code(" → ".join(agent.trace), language=None)
            st.caption(t("Последний запрос", "Last request") + " · " + ss.stats)
            if agent.study.impact:
                st.json({t.label(k): round(v, 3) for k, v in agent.study.impact.items()})
            st.json(agent.current)


st.set_page_config(page_title="CityMatch AI", page_icon="🧭", layout="wide")
st.html(ROOT / "ui/style.css")
ss = st.session_state
top, langbox, keybox, clearbox = st.columns([5, 1.35, 1.85, 1.7], vertical_alignment="center")
top.html('<div class="wordmark"><span>CityMatch <em>AI</em></span></div>')
with langbox:
    lang = (
        st.segmented_control(
            "Language",
            ["RU", "EN"],
            default="RU",
            selection_mode="single",
            key="language",
            label_visibility="collapsed",
        )
        or "RU"
    )
    t = Text(lang.lower())
key = configured_key()
with keybox.popover("DeepSeek", icon=":material/key:", width="stretch"):
    st.caption(
        t(
            "Сообщения и профиль передаются в платный API DeepSeek. Вводите ключ только здесь.",
            "Messages and preferences go to the paid DeepSeek API. Enter your key here only.",
        )
    )
    raw = st.text_input(
        "API key",
        type="password",
        key="input_key",
        placeholder=t("Из окружения", "From environment") if key else "sk-…",
    )
    key = raw.strip() or key

if clearbox.button(t("Сначала", "Reset"), icon=":material/restart_alt:", width="stretch"):
    ss.pop("agent", None)
    ss.pop("retry", None)
if "agent" not in ss:
    ss.agent = Agent(load_catalog())
    ss.dialog = []
agent = ss.agent
st.html('<div class="rule"></div>')
left, right = st.columns([0.87, 1.35], gap="large")
with left:
    conversation()
with right:
    show_results(t, agent)
