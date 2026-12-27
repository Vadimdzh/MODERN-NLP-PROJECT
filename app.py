"""CityMatch AI. Run from this directory with python -m streamlit run app.py."""

import json
import os
import time
from html import escape
from pathlib import Path

import streamlit as st
import pandas as pd

from agent import DeepSeek, Session, safe_diagnostics
from display import community_overview, explain_selection, Text, ERRORS, draw_map, fact_table, chips, city_guide
from lifestyle import CARDS
from domain import ROOT, VERSION, BEACHES, load_catalog
from editor import open_editor

st.set_page_config(
    page_title="CityMatch AI", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed"
)
st.html(ROOT / "style.css")
ss = st.session_state


@st.cache_data(show_spinner=False)
def catalog(version, demographics_modified):
    return load_catalog()


def configured_key():
    if os.getenv("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"].strip()
    if any((root / ".streamlit/secrets.toml").exists() for root in (ROOT, Path.home())):
        return str(st.secrets.get("DEEPSEEK_API_KEY", "")).strip()
    return ""


try:
    db = catalog(VERSION, (ROOT / "data/demographics.csv").stat().st_mtime_ns)
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Ошибка каталога / Catalog error · {exc}")
    st.stop()

ss.setdefault("session", Session())
if type(ss.session) is not Session:
    ss.session = Session(**vars(ss.session))
ss.setdefault("history", [])
ss.setdefault("elapsed", 0)
s = ss.session
top, langbox, keybox, clearbox = st.columns([5, 1.35, 1.85, 1.7], vertical_alignment="center")
with top:
    st.html(
        """<div class="wordmark"><svg width="37" height="37" viewBox="0 0 40 40" aria-hidden="true"><rect width="40" height="40" rx="12" fill="#006957"/><circle cx="20" cy="20" r="13" fill="none" stroke="#77bda3" stroke-width="1.3"/><path d="M29 10L23 23L11 29L17 16Z" fill="#fffbef"/><circle cx="20" cy="20" r="2.6" fill="#008069"/></svg><span>CityMatch <em>AI</em></span></div>"""
    )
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
            "При включении текст запроса и профиль передаются DeepSeek. Ключ введите только здесь, без личных данных в чате.",
            "When enabled, DeepSeek receives your message and preferences. Enter a key here only. Avoid personal information in chat.",
        )
    )
    raw = st.text_input(
        "API key",
        type="password",
        key="input_key",
        placeholder=t("Из окружения", "From environment") if key else "sk-…",
    )
    key = raw.strip() or key
    enabled = st.toggle(
        t("Использовать DeepSeek", "Use DeepSeek"), value=False, key="enabled", disabled=not key
    )
    if not key:
        st.caption(
            t(
                "Без ключа доступны локальные команды и форма.",
                "Local commands and filters work without a key.",
            )
        )
    use_api = bool(key and enabled)
if clearbox.button(t("Сначала", "Reset"), icon=":material/restart_alt:", width="stretch"):
    for item in list(ss):
        if item not in ("language", "input_key", "enabled"):
            del ss[item]
    st.rerun()
st.html('<div class="rule"></div>')


def record(message, mode):
    result = s.snapshot(db)
    answer = t.response(s, db, result)
    if s.status == "search" and not s.question:
        profile = result["profile"]
        methods = []
        if profile["budget_usd"] or profile["bounds"] or profile["work"] or profile["region"] or profile["state_code"] or profile["beach"] or profile["exclude"]:
            methods.append(t("фильтры", "filters"))
        if profile["preferences"]:
            methods.append(t("числовой рейтинг", "numeric ranking"))
        if "E5" in result["engines"].values():
            methods.append(t("эмбеддинги E5 и поиск по словам", "E5 embeddings and keyword search"))
        if "lexicon" in result["engines"].values():
            methods.append(t("словарь", "dictionary"))
        if methods:
            answer += t(" Учтены ", " Applied ") + ", ".join(methods) + "."
    ss.history = (ss.history + [(message, answer)])[-25:]
    ss.last_mode = mode


def submit(text):
    before = time.monotonic()
    with st.spinner(t("Проверяю условия…", "Checking conditions…")):
        backend = DeepSeek(key) if use_api else None
        s.turn(db, text, backend, t.lang)
    ss.elapsed = round(time.monotonic() - before, 2)
    record(text, "DeepSeek" if use_api else "Local")
    try:
        log = ROOT / "runs" / ("tests" if "PYTEST_CURRENT_TEST" in os.environ else "")
        log.mkdir(exist_ok=True)
        with (log / "turns.jsonl").open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    dict(
                        snapshot=VERSION,
                        locale=t.lang,
                        actions=s.trace,
                        elapsed=ss.elapsed,
                        count=(
                            s.snapshot(db)["eligible_count"]
                            if s.status not in ("ask", "failed")
                            else None
                        ),
                        topic=s.pending,
                        status=s.status,
                        error=s.error,
                        validation=safe_diagnostics(s.diagnostics),
                        model="deepseek-flash" if use_api else "rules",
                        tokens=s.tokens,
                    )
                )
                + "\n"
            )
    except OSError:
        ss.log_failed = True
    st.rerun()


def direct(name, args, caption):
    s.local(db, name, args)
    record(caption, "UI")
    st.rerun()


if ss.pop("notice", None):
    record(t("Обновлены условия", "Updated filters"), "UI")
r = s.snapshot(db)
ids = r["ordered_ids"]
p = r["profile"]
if any(x["feature"] == "violent_rate" for x in p["bounds"] + p["preferences"]):
    st.info(t("FBI 2025 · зарегистрированные насильственные преступления на 100 тыс. жителей территории полиции. Границы могут отличаться от городских. Для Гонолулу учтена вся территория полиции. Данных для Орландо, Джэксонвилла и Хило нет. Безопасность районов не оценивалась.",
              "FBI 2025 · recorded violent crimes per 100k in the reporting jurisdiction. Boundaries may differ from city limits. Honolulu covers the entire police jurisdiction. Orlando, Jacksonville and Hilo unavailable. Neighborhood safety is not assessed."))
name = lambda k: db[k]["label"]
comparing = s.comparison is not None and len(s.focus) > 1
city_ids = sorted(r["rows"], key=name)
left, right = st.columns([0.87, 1.35], gap="large")
with left:
    mode = "DeepSeek Flash" if use_api else t("Локальный режим", "Local mode")
    st.html(f'<div class="kicker">● &nbsp; {mode}</div>')
    if not ss.history:
        st.html(
            '<div class="hero">'
            + t("Куда переехать<br>в США?", "Where to live<br>in the US?")
            + '</div><div class="dek">'
            + t(
                "Опишите свой идеальный выходной и бюджет на жильё. Сравню 157 городов по вашим условиям.",
                "Describe your ideal weekend and rent budget. I’ll compare 157 cities against your preferences.",
            )
            + "</div>"
        )
    else:
        with st.container(height=255, autoscroll=True, border=False):
            parts = []
            for question, answer in ss.history:
                parts.append(
                    '<div class="note-user">'
                    + escape(question)
                    + '</div><div class="note-agent"><b>CityMatch</b>'
                    + escape(answer)
                    + "</div>"
                )
            st.html('<div class="chatlog">' + "".join(parts) + "</div>")
    if s.error:
        st.warning(
            t(*ERRORS[s.error])
            + t(
                " Автоматический переход на локальные правила отключён.",
                " Local parsing is available only on request.",
            )
        )
        if s.status == "failed" and s.failed_query:
            if use_api and st.button(t("Повторить с DeepSeek", "Retry with DeepSeek"), width="stretch"):
                submit(s.failed_query)
            if st.button(t("Попробовать без API", "Try offline"), width="stretch"):
                message = s.failed_query
                s.turn(db, message, lang=t.lang)
                record(message, "Local")
                st.rerun()
    if s.preview is not None and not comparing:
        st.info(
            t(
                "Предпросмотр. Основной профиль пока не изменён.",
                "Preview only. Your saved profile is unchanged.",
            )
        )
        for i, col in enumerate(st.columns(2)):
            if col.button(
                t("Применить", "Apply") if i == 0 else t("Отмена", "Cancel"),
                width="stretch",
                key="decision" + str(i),
            ):
                s.decide(i == 0)
                record(t("Применить", "Apply") if i == 0 else t("Отмена", "Cancel"), "UI")
                st.rerun()
    if s.question:
        for i, f in enumerate(s.question["pair"]):
            choice = t.priority_label(r["profile"], f)
            if st.button(
                choice + " · " + db[s.question["leaders"][i]]["city"],
                width="stretch",
                key="prior" + str(i),
            ):
                s.select_priority(f)
                record(choice, "UI")
                st.rerun()
        if st.button(t("Пропустить", "Skip"), type="tertiary"):
            s.select_priority()
            record(t("Без уточнения", "Skip"), "UI")
            st.rerun()
    elif p["beach"] == "any" and s.status == "search":
        for col, kind, label in zip(
            st.columns(2),
            ("ocean", "lake"),
            (t("Только океан", "Ocean only"), t("Только озеро", "Lake only")),
        ):
            if col.button(label, width="stretch"):
                direct("search", {"patch": {"beach": kind}}, label)
    elif s.pending == "unsupported" and s.unverified:
        if st.button(t("Пропустить эти пожелания", "Skip these preferences"), width="stretch"):
            submit(t("Продолжить", "Continue"))
    elif s.pending in ("bedrooms", "city", "preserve"):
        choices = {
            "bedrooms": [t("Одна спальня", "One bedroom"), t("Две спальни", "Two bedrooms")],
            "city": ["Portland, ME", "Portland, OR"],
            "preserve": [t("Климат", "Climate"), t("Население", "Population")],
        }[s.pending]
        for c, x in zip(st.columns(2), choices):
            if c.button(x, width="stretch"):
                submit(x)
    text = st.chat_input(
        t("Например, аренда до $1500…", "E.g. rent up to $1,500…"), max_chars=2000, key="chat"
    )
    if text and text.strip():
        submit(text.strip())
    if use_api:
        st.caption(t("DeepSeek разбирает каждое сообщение. Локальные правила включаются только по вашему выбору.",
                     "DeepSeek interprets each message. Local parsing requires your explicit choice."))
    else:
        st.caption(
            t(
                "Поиск по описаниям работает локально. Для сложных диалогов можно подключить DeepSeek.",
                "Description search runs locally. Enable DeepSeek for more complex dialogue.",
            )
        )
    if st.button(
        t("Настроить условия", "Edit filters"),
        icon=":material/tune:",
        type="primary",
        width="stretch",
        disabled=s.preview is not None,
    ):
        open_editor(t, s, db)
    if not ss.history:
        st.html('<div class="kicker">' + t("Попробуйте пример", "Try an example") + "</div>")
        examples = [
            (
                t("Удалённая работа и аренда до $1 400", "Remote work and rent up to $1,400"),
                "T01",
                "work",
            ),
            (
                t("Как Сан-Франциско, на 30% дешевле", "Like San Francisco, 30% cheaper"),
                "T07",
                "savings",
            ),
            (
                t(
                    "Сравнить Chicago, Denver и Pittsburgh",
                    "Compare Chicago, Denver and Pittsburgh",
                ),
                "T06",
                "compare_arrows",
            ),
        ]
        samples = {
            v["id"]: v[t.lang] for v in json.loads((ROOT / "examples/acceptance.json").read_bytes())
        }
        with st.container(key="examples"):
            if st.button(
                t("Старые улочки, джаз и лес", "Historic streets, jazz and woods"),
                key="guide",
                icon=":material/explore:",
                width="stretch",
            ):
                submit(
                    t(
                        "Хочу уютные старинные улочки, джазовые концерты и лесные тропы.",
                        "I love cozy historic streets, jazz concerts and forest trails.",
                    )
                )
            for label, ident, icon in examples:
                if st.button(label, key=ident, icon=f":material/{icon}:", width="stretch"):
                    submit(samples[ident])
            if st.button(
                t("Велосипед и пляж", "Cycling and beaches"),
                key="lifestyle",
                icon=":material/directions_bike:",
                width="stretch",
            ):
                submit(
                    t(
                        "Хочу велик, сказку, пляж, людей",
                        "I want bikes, a fairy tale, a beach and people",
                    )
                )
    else:
        if comparing:
            st.caption(t("Условия сравнения действуют только для выбранных городов. Профиль сохранён.", "Comparison criteria apply only to the selected cities. Your profile is unchanged."))
        if s.current or comparing:
            st.html('<div class="kicker">' + t("Мои условия", "My criteria") + "</div>")
            chips(t, s, db, r)
            if p["interests"]:
                if "missing" in r["engines"].values():
                    st.warning(
                        t(
                            "Для части пожеланий нет совпадений по словарю. Подключите E5 или измените текст.",
                            "Some phrases have no dictionary matches. Enable E5 or rephrase.",
                        )
                    )
                st.caption(
                    t("Поиск по описаниям · ", "Description search · ")
                    + ", ".join(sorted(set(r["engines"].values())))
                )
                if not comparing and st.button(
                    t("Убрать пожелания об образе жизни", "Clear lifestyle preferences"),
                    key="clear_style",
                    type="tertiary",
                ):
                    direct(
                        "search",
                        {"patch": {"interests": None}},
                        t("Без описаний", "Without descriptions"),
                    )
        if not comparing and s.preview is None and p["bedrooms"]:
            opts = [
                (
                    t("Две спальни", "Two bedrooms")
                    if p["bedrooms"] == 1
                    else t("Одна спальня", "One bedroom")
                ),
                t("А если бюджет до $900?", "What if rent is capped at $900?"),
            ]
            for i, c in enumerate(st.columns(2)):
                if c.button(opts[i], width="stretch", key="follow" + str(i)):
                    submit(opts[i])
        with st.expander(t("Ход агента", "Agent activity")):
            st.write(" → ".join(s.trace))
            st.caption(
                f"{ss.get('last_mode','UI')} · {ss.elapsed if ss.get('last_mode')!='UI' else 0} s · {s.tokens} tokens · {VERSION}"
            )
            if s.diagnostics and st.toggle(t("Режим разработчика · последний запрос", "Developer mode · last turn"), key="debug_calls"):
                st.caption(t("Аргументы могут содержать личные данные. В журнал пишутся только коды ошибок и известные имена полей.",
                             "Arguments may include personal data. Only error codes and known field names are logged for validation."))
                for i, item in enumerate(s.diagnostics,1):
                    st.text(t(f"Вызов {i}",f"Call {i}"))
                    st.json(item)
            if ss.get("log_failed"):
                st.warning(t("Журнал недоступен", "Log unavailable"))
    with st.expander(t("Данные и ограничения", "Data and limitations")):
        st.markdown(
            t(
                "Описания отражают отдельные места и события. Они не измеряют дружелюбие, частоту мероприятий или время в пути. Велосеть и доступ к паркам на велосипеде оценены по шкале 0–100. Для Нью-Йорка использовано среднее по районам с весами по населению.",
                "Descriptions cover selected places and events. They do not measure friendliness, event frequency or travel times. Cycling network and park access by bike use a 0–100 scale. NYC uses a population-weighted borough average.",
            )
        )
        st.markdown(
            "[PeopleForBikes 2026](https://cityratings.peopleforbikes.org/about/methodology) · [Multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small)"
        )
        st.markdown(
            t(
                "Аренда — историческая медиана с коммунальными расходами, не цена объявления. Доля поездок на работу среди работающих вне дома не определяет удобство транспорта. На карте отмечены города GeoNames. Жара от 32,2 °C, мороз до 0 °C. График проверяется на всех датах 2027 года.",
                "Rent is a historical median including utilities, not a listing price. Commute shares among on-site workers do not measure transport quality. Map points are GeoNames cities. Hot days ≥90 °F, freezing days ≤32 °F. Work hours checked across 2027.",
            )
        )
        st.markdown(
            "[ACS 2020–2024](https://api.census.gov/data/2024/acs/acs5/groups/B25031.html) · [NOAA 1991–2020](https://www.ncei.noaa.gov/access/us-climate-normals/index.html) · [US Atlas](https://github.com/topojson/us-atlas)"
        )
        st.markdown("[ACS · B03002](https://censusreporter.org/tables/B03002/) · [B04006](https://censusreporter.org/tables/B04006/) · [B05002](https://censusreporter.org/tables/B05002/) · [FEC 2024](https://www.fec.gov/documents/5645/2024presgeresults.xlsx)")
        st.caption(t("ACS 2020–2024 · латиноамериканское происхождение выделено отдельно от семи остальных групп. Происхождение по самоописанию может быть множественным. Выборы — голоса в штате за президента в 2024 году.",
                     "ACS 2020–2024 · Hispanic origin is separate from seven non-Hispanic groups. Multiple ancestries are possible. Election results are statewide presidential votes in 2024."))
        st.caption(t("Образ жизни · фрагменты Wikipedia и Wikivoyage на английском, CC BY-SA 4.0. Снегопады известны для 90 городов. Для PM2.5 учитываются станции в пределах 50 км.",
                     "Lifestyle · English Wikipedia and Wikivoyage excerpts, CC BY-SA 4.0. Snowfall covers 90 cities. PM2.5 stations within 50 km only."))
        st.download_button(t("Скачать данные о происхождении", "Download ancestry estimates"),
                           (ROOT/"data/ancestry.csv").read_bytes(), "ancestry.csv")
        st.download_button(
            t("Скачать данные", "Download data"),
            pd.DataFrame.from_dict(db, orient="index").rename_axis("place_id").to_csv().encode("utf-8-sig"),
            "cities.csv",
            "text/csv",
        )

with right:
    st.html(
        '<div class="section">'
        + t("Города США", "US cities")
        + "<small>"
        + (
            t("Предыдущие условия", "Previous criteria")
            if s.status in ("ask", "failed")
            else t(f"Сравнение · {len(s.focus)}", f"Comparing {len(s.focus)}") if comparing
            else t(f"Подходят {len(ids)} из {len(db)}", f"{len(ids)} of {len(db)} match")
        )
        + "</small></div>"
    )
    if s.current or comparing:
        explain_selection(t, db, r)
    view = st.segmented_control(
        t("Вид", "View"),
        ["map", "compare"] if comparing else ["map", "compare", "all"],
        default="compare" if comparing else "map",
        format_func={
            "map": t("Карта", "Map"),
            "compare": t("Сравнение", "Compare"),
            "all": t("Все города", "All cities"),
        }.get,
        label_visibility="collapsed",
        key="view" + str(s.revision),
    )
    if (view or "map") == "map":
        if len(s.focus) > 1:
            fact_table(t, db, r, s.focus)
        if not ids:
            st.warning(
                t(
                    "Ни один город не соответствует всем условиям.",
                    "No city meets all your conditions.",
                )
            )
            for i, alt in enumerate(r["alternatives"]):
                changes = " · ".join(
                    t.label(f) + (" ≤ " if side == "upper" else " ≥ ") + t.value(f, val)
                    for f, side, val, _ in alt["reasons"]
                )
                if st.button(
                    changes + "  →  " + t(f"подходят {alt['count']}", f"{alt['count']} eligible"),
                    key="alt" + str(i),
                    width="stretch",
                ):
                    direct("search", {"patch": alt["patch"], "preview": True}, changes)
            if not r["alternatives"]:
                st.caption(
                    t(
                        "Пересмотрите ограничения вручную.",
                        "Please review the constraints manually.",
                    )
                )
        with st.container(border=True):
            draw_map(t, db, r, s.focus)
            st.caption(
                t(
                    "Города GeoNames · наведите для подробностей",
                    "GeoNames cities · hover for details",
                )
            )
        if ids and len(s.focus) < 2:
            ranked = r["rows"][ids[0]]["score"] is not None
            title = (
                t("Лучшие совпадения", "Best matches")
                if ranked
                else t("По алфавиту", "Alphabetical")
            )
            st.html(
                '<div class="section">'
                + title
                + "<small>"
                + t("Медиана аренды · ACS 2020–2024", "Median rent · ACS 2020–2024")
                + "</small></div>"
            )
            listing = []
            for i, k in enumerate(ids[:5]):
                c, row = db[k], r["rows"][k]
                price = t.money(row["rent"]) if p["bedrooms"] else t.money(c["rent_1br"])
                price += " · " + str(p["bedrooms"] or 1) + " BR"
                if row["borderline"]:
                    price += " ≈"
                features = list(row["contributions"]) or ["jan_f", "jul_f"]
                more = " · ".join(
                    t.label(f) + " " + t.value(f, c[f])
                    for f in features[:3]
                    if f != "rent" and f in c
                )
                main = t.number(row["score"], 1) + " / 100" if ranked else price
                if any(w["feature"]=="national_park_km" for w in p["preferences"]+p["bounds"]):
                    more = escape(c["nearest_park"]) + (t(" (остров Мауи)", " (Maui)") if c["park_code"] == "HALE" else "") + " · " + t.number(c["national_park_km"],1) + t(" км"," km") + "<br>" + more
                if p["interests"]:
                    detail = " · ".join(escape(CARDS[k][f][t.lang]) for f in p["interests"])
                    more = detail + ("<br>" + more if more else "")
                listing.append(
                    f'<div class="match"><span class="pos">{i+1:02}</span><div><strong>{name(k)}</strong><small>{more}</small></div><div class="num">{main}<small>{price if ranked else ""}</small></div></div>'
                )
            st.html("".join(listing))
            if p["interests"]:
                with st.expander(
                    t("Где побывать в первой тройке", "Explore the top three"), expanded=True
                ):
                    for k in ids[:3]:
                        st.markdown("#### " + name(k))
                        city_guide(t, db, k, p["interests"])
            if p["beach"]:
                st.caption(
                    t(
                        "Источники по пляжам · данные есть для 17 из 157 городов",
                        "Beach sources · data for 17 of 157 cities",
                    )
                )
                st.markdown(" · ".join(f"[{BEACHES[k][1]}]({BEACHES[k][2]})" for k in ids[:5]))
            if any(r["rows"][k]["borderline"] for k in ids[:5]):
                st.caption(
                    t(
                        "≈ Лимит в пределах погрешности оценки.",
                        "≈ Rent limit within the margin of error.",
                    )
                )
        with st.expander(t("Почему этот город?", "Why this city?"), expanded=len(s.focus) == 1):
            order = (s.focus or ids[:1]) + [k for k in city_ids if k not in (s.focus or ids[:1])]
            choice = st.selectbox(
                t("Город", "City"), order, format_func=name, key="why" + str(s.revision)
            )
            row = r["rows"][choice]
            city_guide(t, db, choice, p["interests"])
            if choice in BEACHES:
                st.markdown(f"[{BEACHES[choice][1]}]({BEACHES[choice][2]})")
            for reason in row["violations"]:
                st.write(t.reason(reason))
            if not row["violations"] and row["contributions"]:
                for f, v in row["contributions"].items():
                    st.progress(
                        min(1.0, v / 100),
                        text=t.label(f) + " · " + t.number(v, 1) + t(" балла", " pts"),
                    )
            if row["times"]:
                st.caption(t("Начало работы с примерами дат", "Work starts · sample dates"))
                st.write("  ·  ".join(f"{h} ({d})" for h, d in row["times"].items()))
            community_overview(t, db, [choice])
            fact_table(t, db, r, [choice])
    elif view == "compare":
        chosen = s.focus if comparing else st.multiselect(
            t("От двух до четырёх городов", "Two to four cities"),
            city_ids,
            default=s.focus if len(s.focus) > 1 else ids[:3],
            format_func=name,
            max_selections=4,
            key="cmp" + str(s.revision),
        )
        if len(chosen) >= 2:
            community_overview(t, db, chosen)
            fact_table(t, db, r, chosen)
    else:
        fact_table(t, db, r, ids + sorted(r["excluded"], key=name))
    st.caption(
        t(
            "Аренда с коммунальными расходами · ACS 2020–2024. Климат · NOAA 1991–2020.",
            "Rent including utilities · ACS 2020–2024. Climate · NOAA 1991–2020.",
        )
    )
