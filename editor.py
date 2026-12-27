from datetime import time
import streamlit as st
from domain import Clarify, FEATURES, pref
from display import PROMPTS, BEACH_LABELS, REGIONS
from agent import Session
from lifestyle import LABELS as STYLE_LABELS


def open_editor(t, s, db):
    @st.dialog(t("Условия переезда", "Moving preferences"), width="large")
    def editor():
        state = s.current
        cities = sorted(db, key=lambda k: db[k]["label"])
        name = lambda k: db[k]["label"]
        token = f"form-{s.revision}-{t.lang}-"
        sim = state.get("similar") or {}
        same = st.toggle(
            t("Найти похожий город", "Find similar cities"), value=bool(sim), key=token + "sim"
        )
        if same:
            ref = st.selectbox(
                t("Город-образец", "Reference city"),
                cities,
                index=cities.index(sim.get("reference", cities[0])),
                format_func=name,
                key=token + "ref",
            )
            keep = st.multiselect(
                t("Что сохранить", "Keep similar"),
                FEATURES,
                sim.get("preserve", ["jan_f", "jul_f"]),
                format_func=t.label,
                key=token + "keep",
            )
            pct = st.number_input(
                t(
                    "Дешевле минимум на %, 0 без ограничения",
                    "Minimum rent saving in %, 0 for no limit",
                ),
                0,
                99,
                sim.get("cheaper_pct") or 0,
                key=token + "pct",
            )
        a, b = st.columns(2)
        beds = a.selectbox(
            t("Отдельные спальни", "Bedrooms"),
            [None, 1, 2],
            index=state.get("bedrooms") or 0,
            format_func=lambda x: str(x) if x else t("Не важно", "Any"),
            key=token + "beds",
        )
        cap = b.number_input(
            t("Лимит аренды, $ в месяц", "Rent limit, $ per month"),
            1,
            100000,
            state.get("budget_usd"),
            placeholder=t("Без лимита", "No limit"),
            key=token + "cap",
        )
        st.caption(
            t(
                "Медиана ACS 2020–2024 с коммунальными расходами. Выберите число спален для расчёта аренды.",
                "ACS 2020–2024 median including utilities. Choose bedrooms to use rent.",
            )
        )
        kinds = [None, *BEACH_LABELS]
        codes = [None, *sorted({c["state"] for c in db.values()} | ({state["state_code"]} if state.get("state_code") else set()))]
        state_code = st.selectbox(t("Штат", "State"), codes,
            index=codes.index(state.get("state_code")),
            format_func=lambda x: {"AK": t("Аляска · AK", "Alaska · AK"), "HI": t("Гавайи · HI", "Hawaii · HI"),
                                   "KY": t("Кентукки · KY", "Kentucky · KY"), "DE": t("Делавэр · DE", "Delaware · DE")}.get(x, x or t("Любой", "Any")),
            key=token+"state_code")
        regions = [None, *REGIONS]
        region = st.selectbox(t("Регион США", "US region"), regions,
            index=regions.index(state.get("region")),
            format_func=lambda x: t(*REGIONS[x]) if x else t("Любой", "Any"),
            key=token+"region")
        old_party = next((b for b in state.get("bounds") or [] if b["feature"]=="gop_state"), {})
        party = st.selectbox(
            t("Обязательный результат выборов в штате · 2024", "Required statewide winner · 2024"),
            [None, 0, 1],
            index=2 if old_party.get("lower")==1 else 1 if old_party.get("upper")==0 else 0,
            format_func=lambda x: t("Не важно", "Any") if x is None else t.value("gop_state",x),
            key=token+"party",
        )
        beach = st.selectbox(
            t("Пляж в городе · частичная выборка", "City beach · partial coverage"),
            kinds,
            index=kinds.index(state.get("beach")),
            format_func=lambda k: t(*BEACH_LABELS[k]) if k else t("Не важно", "No filter"),
            key=token + "beach",
        )
        interests = state.get("interests") or {}
        selected = {}
        with st.expander(t("Образ жизни", "Lifestyle"), expanded=bool(interests)):
            st.caption(
                t(
                    "Напишите своими словами, что вам нравится. Удалите текст, чтобы убрать пожелание.",
                    "Describe what you like in your own words. Clear a field to remove it.",
                )
            )
            hints = [
                t("Старинные улочки и брусчатка", "Historic cobblestone streets"),
                t("Джаз и концерты в барах", "Jazz and live music in bars"),
                t("Горные тропы и лес", "Mountain trails and woods"),
            ]
            for (topic, label), hint in zip(STYLE_LABELS.items(), hints):
                phrase = st.text_input(
                    t(*label),
                    value=interests.get(topic, ""),
                    max_chars=300,
                    placeholder=hint,
                    key=token + topic,
                ).strip()
                if phrase:
                    selected[topic] = phrase
        work = state.get("work") or {}
        if st.toggle(
            t("График удалённой работы", "Remote working hours"),
            value=bool(work),
            key=token + "shift",
        ):
            a, b, c = st.columns([1.5, 1, 1])
            zones = sorted(
                {v["tz"] for v in db.values()}
                | {"Europe/London", "Europe/Moscow", "UTC", work.get("zone", "America/New_York")}
            )
            zone = a.selectbox(
                t("Пояс работодателя", "Employer zone"),
                zones,
                zones.index(work.get("zone", "America/New_York")),
                key=token + "zone",
            )
            start = b.time_input(
                t("Начало", "Start"),
                time.fromisoformat(work.get("start", "09:00")),
                key=token + "start",
                step=60,
            )
            minimum = c.time_input(
                t("Местное время от", "Local start from"),
                time.fromisoformat(work.get("earliest_local", "07:00")),
                key=token + "earliest",
                step=60,
            )
            work = dict(
                zone=zone, start=start.strftime("%H:%M"), earliest_local=minimum.strftime("%H:%M")
            )
        else:
            work = None
        st.markdown(t("**Приоритеты**", "**Priorities**"))
        st.caption(
            t(
                "Вес от 1 до 3. Чем он выше, тем важнее критерий. Температура в °C, осадки в мм.",
                "Weight from 1 to 3. Higher means more important. Temperatures in °F and precipitation in inches.",
            )
        )
        prefs = {w["feature"]: w for w in state.get("preferences") or []}
        chosen = st.multiselect(
            t("Ранжировать по", "Rank by"),
            FEATURES,
            list(prefs),
            format_func=t.label,
            key=token + "prefs",
        )
        weights = []
        dirs = {
            "min": t("Меньше", "Lower"),
            "max": t("Больше", "Higher"),
            "near": t("Около", "Near"),
        }
        for f in chosen:
            p = prefs.get(
                f,
                pref(
                    f,
                    (
                        "max"
                        if f.endswith(("_ancestry_pct", "_nh_pct")) or f in ("gop_state", "foreign_born_pct", "diversity_pct", "hispanic_pct") or f
                        in (
                            "transit_pct",
                            "bike_pct",
                            "bike_network",
                            "park_bike",
                            "walk_pct",
                            "jan_f",
                            "population", "income_usd", "wfh_pct", "relief_m",
                        )
                        else "min"
                    ),
                ),
            )
            a, b, c = st.columns([2, 1, 1])
            d = a.selectbox(
                t.label(f),
                list(dirs),
                list(dirs).index(p["direction"]),
                format_func=({"min": t.value(f,0), "max":t.value(f,1), "near":dirs["near"]}.get
                             if f=="gop_state" else dirs.get),
                key=token + f + "dir",
            )
            weight = b.selectbox(
                t("Вес", "Weight"), [1, 2, 3], p["weight"] - 1, key=token + f + "weight"
            )
            target = None
            if d == "near":
                v = c.number_input(
                    t("Цель", "Target"),
                    value=float(t.convert(f, p.get("target") or 0)),
                    key=token + f + "target",
                )
                target = t.convert(f, v, True)
            weights.append(pref(f, d, weight, target))
        bounds = {b["feature"]: b for b in state.get("bounds") or [] if b["feature"] != "gop_state"}
        limits = [] if party is None else [dict(feature="gop_state",lower=party,upper=party)]
        with st.expander(
            t("Обязательные границы и исключения", "Hard constraints and exclusions"),
            expanded=bool(bounds or state.get("exclude")),
        ):
            fields = st.multiselect(
                t("Показатели", "Metrics"),
                [f for f in FEATURES[1:] if f!="gop_state"],
                list(bounds),
                format_func=t.label,
                key=token + "bounds",
            )
            for f in fields:
                row = {"feature": f}
                for col, side, title in zip(
                    st.columns(2), ("lower", "upper"), [t("от", "min"), t("до", "max")]
                ):
                    val = t.convert(f, bounds.get(f, {}).get(side))
                    x = col.number_input(
                        f"{t.label(f)} · {title}",
                        value=val if val is None else float(val),
                        key=token + f + side,
                        step=0.1,
                    )
                    if x is not None:
                        row[side] = t.convert(f, x, True)
                limits.append(row)
            exclude = st.multiselect(
                t("Исключить", "Exclude"),
                cities,
                state.get("exclude") or [],
                format_func=name,
                key=token + "exclude",
            )
        if st.button(
            t("Показать города", "Show cities"), type="primary", width="stretch", key=token + "go"
        ):
            args = dict(
                patch=dict(
                    bedrooms=beds,
                    interests=selected,
                    beach=beach,
                    region=region,
                    state_code=state_code,
                    budget_usd=cap,
                    work=work,
                    bounds=limits,
                    preferences=weights,
                    exclude=exclude,
                )
            )
            if same:
                args.update(reference=ref, preserve=keep, cheaper_pct=pct or None)
            fresh = Session(revision=s.revision)
            try:
                fresh.local(db, "similar" if same else "search", args)
            except Clarify as exc:
                st.error(t(*PROMPTS[exc.topic]))
            except ValueError:
                st.error(
                    t(
                        "Проверьте границы, единицы и выбранные признаки.",
                        "Check bounds, units and selected features.",
                    )
                )
            else:
                st.session_state.session = fresh
                st.session_state.notice = "filters"
                st.rerun()

    editor()
