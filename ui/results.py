"""Показываем результаты ранжирования и первичные данные, в том числе для исключённых городов."""

from html import escape

import pandas as pd
import streamlit as st

from core.catalog import BEACHES, CARDS, DATA, beach_for
from core.semantic import TOPICS
from .map import draw_map
from .text import BEACH_LABELS, LABELS


def city_guide(t, db, k):
    for topic in TOPICS:
        card = CARDS[k][topic]
        link = f"[{card['place']}](<{card['url']}>)"
        if "more" in card:
            link += f" · [{t('Возраст жилья', 'Housing age')}]({card['more']})"
        st.markdown(f"**{t.label(topic)}** · {link} — {card[t.lang]}")
    for kind, beach in BEACHES.get(k, {}).items():
        st.markdown(f"**{t(*BEACH_LABELS[kind])}** · [{beach['name']}](<{beach['url']}>)")
    if k in BEACHES:
        st.caption(
            t(
                "Перед поездкой уточните доступ и условия купания.",
                "Check access and swimming conditions before visiting.",
            )
        )
    if db[k]["bike_network"] is None:
        st.caption(
            t(
                "У этого города нет оценки PeopleForBikes.",
                "PeopleForBikes has no score for this place.",
            )
        )
    st.caption(
        " · ".join(
            t.label(f) + " " + t.value(f, db[k][f])
            for f in ("bike_network", "park_bike", "bike_pct")
        )
    )
    if db[k]["bna_scope"] == "boroughs":
        st.caption(
            t(
                "Нью-Йорк · средние баллы пяти районов с весами по населению.",
                "NYC · population-weighted averages of the five boroughs.",
            )
        )


def fact_table(t, db, r, keys):
    records = []
    for k in keys:
        c, row = db[k], r.rows[k]
        info = {
            t("Город", "City"): c["label"],
            t("Статус", "Status"): " · ".join(t.reason(x) for x in row.violations)
            or t("Подходит", "Eligible"),
        }
        info[t("Пляж", "Beach")] = " · ".join(b["name"] for b in BEACHES.get(k, {}).values()) or t(
            "Нет данных", "Unknown"
        )
        if row.score is not None:
            info[t("Балл", "Score")] = round(row.score, 1) if not row.violations else None
        for b in (1, 2):
            info[f"{b} " + t("спальня" if b == 1 else "спальни", "BR") + " · ACS"] = (
                t.money(c[f"rent_{b}br"]) + " ± " + t.money(c[f"moe_{b}br"])
            )
        if row.times:
            info[t.label("work")] = " / ".join(row.times)
        info.update({t.label(f): t.value(f, c[f]) for f in LABELS if f in c})
        for topic in TOPICS:
            card = CARDS[k][topic]
            info[t.label(topic)] = card["place"] + " · " + card[t.lang]
        info[t("Часовой пояс", "Time zone")] = c["tz"]
        info[t("Метеостанция", "Station")] = c["station_name"]
        records.append(info)
    df = pd.DataFrame(records)
    if len(keys) <= 4:
        df = df.set_index(t("Город", "City")).T.fillna("—").astype(str)
        st.table(df, border="horizontal")
    else:
        st.dataframe(df, width="stretch", hide_index=True, height=420)


def shortlist(t, db, result):
    for index, key in enumerate(result.ids[:5], 1):
        city, row = db[key], result.rows[key]
        facts = []
        if row.rent:
            facts.append(t.money(row.rent))
        if row.times:
            facts.append(" / ".join(row.times))
        if result.profile.beach:
            facts.append(beach_for(key, result.profile.beach)["name"])
        for feature in sorted(row.contributions, key=row.contributions.get, reverse=True)[:2]:
            if feature in TOPICS:
                facts.append(CARDS[key][feature]["place"])
            elif feature in city:
                facts.append(t.label(feature) + " " + t.value(feature, city[feature]))
        if not facts:
            facts.append(t.label("population") + " " + t.number(city["population"]))
        score = "" if row.score is None else t.number(row.score, 1)
        st.html(f"""<div class="match"><span class="pos">{index:02}</span>
            <div><strong>{escape(city['label'])}</strong><small>{escape(' · '.join(facts))}</small></div>
            <div class="num">{score}</div></div>""")


def details(t, agent, key):
    city, row = agent.db[key], agent.result.rows[key]
    st.markdown(f"**{city['label']}**")
    if city["is_cdp"]:
        st.caption(t("Статистическая территория Census (CDP)", "Census-designated place (CDP)"))
    st.caption(
        " · ".join(
            f"{n} BR {t.money(city[f'rent_{n}br'])} ± {t.money(city[f'moe_{n}br'])}" for n in (1, 2)
        )
        + " · ACS 2020–2024"
    )
    for problem in row.violations:
        st.caption(t.reason(problem))
    if row.contributions and not row.violations:
        points = " + ".join(f"{t.label(f)} {t.number(x, 1)}" for f, x in row.contributions.items())
        st.write(f"{points} ≈ {t.number(row.score, 1)} / 100")
    if row.times:
        st.caption(" · ".join(f"{date} → {time}" for time, date in row.times.items()))
    city_guide(t, agent.db, key)


def stability(t, agent):
    study = agent.study
    if not study.robust:
        return
    city = agent.db[study.robust]["label"]
    hits = study.hits[study.robust]
    with st.expander(
        t(
            f"Устойчивость · {city} в тройке {hits} из {study.total} раз",
            f"Stability · {city} in the top three {hits} out of {study.total} times",
        ),
        expanded=agent.trace[-1:] == ["finish"] and "priority" in study.options,
    ):
        st.caption(
            t(
                "Считаем, как часто город входит в тройку при разных трактовках и весах. Учитываем только непустые списки.",
                "We count top-three appearances across different interpretations and weights. Only nonempty lists count.",
            )
        )
        leaders = [study.robust] + [k for k, _ in study.hits.most_common() if k != study.robust]
        for key in leaders[:5]:
            n = study.hits[key]
            st.progress(n / study.total, text=f"{agent.db[key]['label']} · {n}/{study.total}")
        st.caption(t("Как меняется тройка при одном изменении", "Top three after one change"))
        for topic, options in study.options.items():
            st.write(t.label(topic))
            if topic == "priority":
                st.caption(
                    t(
                        "Сначала веса равны. Затем выбранный критерий весит втрое больше второго.",
                        "Weights start equal. Each named criterion then gets three times the weight of the other.",
                    )
                )
            for value, ids in options.items():
                names = " · ".join(agent.db[k]["label"] for k in ids)
                st.text(f"{t.choice(topic, value)} → {names}")


def show_results(t, agent):
    result, db = agent.result, agent.db
    comparing = len(agent.focus) > 1
    title = t("Каталог США", "US catalog")
    if agent.focus:
        title = (
            t("Сравнение", "Comparison") if comparing else t("Почему этот город", "City details")
        )
    elif agent.current:
        title = t("Подходящие города", "Matching cities")
    count = len(agent.focus or result.ids)
    st.html(
        f'<div class="section">{title}<small>{t.number(count)} / {t.number(len(db))}</small></div>'
    )
    if agent.focus:
        if not comparing:
            details(t, agent, agent.focus[0])
        fact_table(t, db, result, agent.focus)
    elif agent.current and result.ids:
        shortlist(t, db, result)
        if result.rows[result.ids[0]].score is not None:
            st.caption(
                t(
                    "Балл из 100 отражает ваши приоритеты.",
                    "Score out of 100 reflects your preferences.",
                )
            )
    elif not result.ids:
        st.info(t("Ни один город не прошёл все фильтры.", "No city satisfies all filters."))

    if agent.current and not agent.focus and result.ids:
        stability(t, agent)
    draw_map(t, db, result, agent.focus)
    rated = sum(c["bike_network"] is not None for c in db.values())
    st.caption(
        t(
            f"Велосеть оценена в {t.number(rated)} местах. Пляжи подтверждены в {len(BEACHES)}. Пропуски не считаем нулями.",
            f"Bike ratings cover {t.number(rated)} places. {len(BEACHES)} have documented beaches. Missing data means unverified.",
        )
    )
    options = list(dict.fromkeys([*agent.focus, *result.ids, *db]))
    with st.expander(t("Карточка города и вклад критериев", "City guide and score breakdown")):
        key = st.selectbox(t("Город", "City"), options, format_func=lambda k: db[k]["label"])
        details(t, agent, key)
    with st.expander(t("Данные и источники", "Data and sources"), on_change="rerun") as sources:
        if not sources.open:
            return
        st.caption(
            t(
                "Аренда в месяц по ACS 2020–2024 с погрешностью. Цены в объявлениях могут отличаться. Климат по нормам NOAA 1991–2020. Точки показывают населённые пункты. Велосеть по PeopleForBikes BNA.",
                "Monthly rent uses ACS 2020–2024 medians and margins of error. Current listings can differ. NOAA 1991–2020 climate normals. Markers represent communities. Bike scores by PeopleForBikes BNA.",
            )
        )
        st.caption(
            t(
                "Карточки дают примеры мест. Выбор зависит от охвата реестров, время работы не проверяется. Использованы NPS, IMLS, Census, EPA и адаптированные данные ",
                "Cards give examples from public registers. Coverage varies and opening hours are unverified. Sources include NPS, IMLS, Census, EPA and adapted data from ",
            )
            + "[GeoNames](https://www.geonames.org/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))."
        )
        fact_table(t, db, result, options)
        st.download_button(
            t("Скачать данные ACS и NOAA", "Download ACS and NOAA data"),
            (DATA / "cities.csv").read_bytes(),
            "cities.csv",
            "text/csv",
        )
