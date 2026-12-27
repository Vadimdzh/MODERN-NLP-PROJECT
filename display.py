"""Localize verified results. Never render HTML supplied by the LLM."""

import json
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from domain import ROOT, BEACHES
from lifestyle import LABELS as STYLE_LABELS, CARDS, source

BEACH_LABELS = {
    "any": ("Любой пляж", "Any beach"),
    "ocean": ("Океан", "Ocean"),
    "bay": ("Залив", "Bay"),
    "lake": ("Озеро", "Lake"),
    "river": ("Река", "River"),
}
UNVERIFIED = {
    "atmosphere": ("атмосферу города", "local atmosphere"),
    "social": ("общение и знакомства", "social life"),
    "schools": ("качество школ", "school quality"),
    "safety": ("безопасность", "safety"),
    "jobs": ("рынок труда", "job opportunities"),
    "nature": ("природу", "natural scenery"),
    "tax": ("налоги", "taxes"),
    "health": ("медицину", "healthcare"),
    "mobility": ("удобство передвижения", "ease of getting around"),
    "other": ("остальные пожелания", "other preferences"),
}

LABELS = {
    **STYLE_LABELS,
    "bike_network": ("Велосеть", "Bike network"),
    "park_bike": ("На велосипеде до парков", "Cycling access to parks"),
    "rent": ("Аренда", "Rent"),
    "population": ("Население", "Population"),
    "transit_pct": ("Общ. транспорт", "Public transit"),
    "walk_pct": ("Пешком", "Walk"),
    "bike_pct": ("На работу на велосипеде", "Bike commutes"),
    "wfh_pct": ("Из дома", "Work from home"),
    "jan_f": ("Январь", "January"),
    "jul_f": ("Июль", "July"),
    "hot_days": ("Жаркие дни", "Hot days"),
    "freeze_days": ("Дни с морозом", "Freezing days"),
    "precip_in": ("Осадки за год", "Annual precipitation"),
    "work": ("Начало работы", "Start time"),
    "excluded": ("Исключён из поиска", "Excluded from search"),
}
PROMPTS = {
    "bedrooms": (
        "Уточните число отдельных спален. Для сравнения аренды нужны 1 или 2 спальни.",
        "How many separate bedrooms do you need? I can compare one or two.",
    ),
    "priority": (
        "Что для вас важнее? Выберите приоритет в условиях или уточните его в сообщении.",
        "Which preference matters more? Edit preferences or tell me in a message.",
    ),
    "city": (
        "Уточните город и штат. В выборке есть Portland, ME и Portland, OR.",
        "Which city and state do you mean? The catalog includes Portland, ME and Portland, OR.",
    ),
    "constraint": (
        "Уточните условия или исправьте их в форме.",
        "Please clarify the constraints or edit the filters.",
    ),
    "budget": (
        "Укажите месячный лимит аренды в долларах США.",
        "What is your monthly rent ceiling in USD?",
    ),
    "unknown": ("Уточните название города из каталога.", "Choose a city from the catalog."),
    "compare": (
        "Укажите от двух до четырёх городов из каталога.",
        "Choose two to four cities from the catalog.",
    ),
    "work": (
        "Задайте часовой пояс, время начала работы и местный минимум в условиях.",
        "Set your employer's time zone, start time and earliest local start in the filters.",
    ),
    "night": (
        "Ночная смена или переход даты. Укажите дневной график либо отключите фильтр времени.",
        "Overnight or ambiguous shift. Set a daytime schedule or disable the time filter.",
    ),
    "preserve": (
        "Чем должны быть похожи города? Например, климатом или численностью населения.",
        "What should be similar? For example, climate or population.",
    ),
    "unsupported": (
        "В каталоге нет таких данных. Можно продолжить с арендой, климатом, населением, графиком и поездками.",
        "Those data are unavailable. Try rent, climate, population, work hours or commuting.",
    ),
    "manual": (
        "Не удалось однозначно определить запрос. Попробуйте пример или откройте условия.",
        "I couldn't identify this request. Try an example or edit the filters.",
    ),
}
ERRORS = {
    "key": ("Проверьте ключ DeepSeek.", "Check your DeepSeek key."),
    "network": ("DeepSeek не отвечает.", "DeepSeek is unavailable."),
    "rate": ("Лимит запросов DeepSeek исчерпан.", "DeepSeek rate limit reached."),
    "invalid": ("Модель вернула некорректный вызов.", "The model returned an invalid call."),
}


class Text:
    def __init__(self, lang):
        self.lang = lang
        self.ru = lang == "ru"

    def __call__(self, ru, en):
        return ru if self.ru else en

    def label(self, feature):
        return self(*LABELS[feature])

    def number(self, n, digits=0):
        s = f"{n:,.{digits}f}"
        return s.replace(",", " ").replace(".", ",") if self.ru else s

    def money(self, n):
        return "$" + self.number(n)

    def convert(self, f, x, reverse=False):
        if self.ru and x is not None:
            if f in ("jan_f", "jul_f"):
                return (x * 1.8 + 32) if reverse else (x - 32) / 1.8
            if f == "precip_in":
                return x / 25.4 if reverse else x * 25.4
        return x

    def value(self, f, x):
        if x is None:
            return "—"
        v = self.convert(f, x)
        if f in ("bike_network", "park_bike"):
            return self.number(v, 1) + " / 100"
        if f == "rent":
            return self.money(v)
        if f in ("jan_f", "jul_f"):
            return self.number(v, 1) + self(" °C", " °F")
        if f.endswith("_pct"):
            return self.number(v, 2) + "%"
        if f == "precip_in":
            return self.number(v, 1) + self(" мм", " in")
        if f == "work":
            return v
        return self.number(v, 1 if f.endswith("days") else 0)

    def reason(self, reason):
        f, side, actual, bound = reason
        if f == "beach":
            return self("Нужный тип пляжа не подтверждён", "Requested beach type unverified")
        if f == "excluded":
            return self.label(f)
        op = ">" if side == "upper" else "<"
        diff = f" (+{self.money(actual-bound)})" if f == "rent" else ""
        return f"{self.label(f)} {self.value(f,actual)} {op} {self.value(f,bound)}{diff}"

    def rule(self, p):
        f, d = p["feature"], p["direction"]
        suffix = {"min": "↓", "max": "↑", "near": "≈ " + self.value(f, p.get("target"))}[d]
        return f"{self.label(f)} {suffix}"

    def response(self, s, db, result):
        answer = self.summary(s, db, result)
        if s.status != "search":
            return answer
        p = result["profile"]
        if p["beach"]:
            answer += self(
                " Есть сведения о пляжах в 15 из 50 городов.", " Beach data cover 15 of 50 cities."
            )
        if any(w["feature"] == "bike_pct" for w in p["preferences"]):
            answer += self(
                " Проценты показывают долю поездок на работу на велосипеде.",
                " Percentages show the bicycle commute share.",
            )
        if result["ordered_ids"] and p["interests"]:
            lead = result["ordered_ids"][0]
            if p["beach"] or s.question:
                details = [
                    CARDS[lead][f]["place"] + " — " + CARDS[lead][f][self.lang]
                    for f in p["interests"]
                ]
                answer += " " + db[lead]["city"] + " · " + ". ".join(details) + "."
            if "social" in p["interests"]:
                answer += self(
                    " Для общения учитываю места встреч и события.",
                    " Social matches use venues and events.",
                )
            if "atmosphere" in p["interests"]:
                answer += self(
                    " Атмосферу сравниваю по примерам архитектуры.",
                    " Atmosphere is based on architectural examples.",
                )
        unseen = set(s.unverified) - set(p["interests"])
        if any(w["feature"] in ("bike_network", "park_bike") for w in p["preferences"]):
            unseen.discard("mobility")
        if unseen:
            missing = ", ".join(self(*UNVERIFIED[k]) for k in sorted(unseen))
            answer += self(
                f" Не оценивал {missing}.", f" Unverified preferences include {missing}."
            )
        if p["beach"] == "any" and not s.question:
            answer += self(
                " Вам нужен океан или подойдёт и озеро?",
                " Do you need an ocean beach, or would a lake work too?",
            )
        return answer

    def summary(self, s, db, result):
        ids = result["ordered_ids"]
        if s.status == "failed":
            return self(
                "Поиск не изменён. Доступны фильтры и локальный режим.",
                "Search unchanged. Filters and local mode are available.",
            )
        if s.status == "ask" and s.pending:
            if s.pending == "unsupported" and s.unverified:
                gaps = ", ".join(self(*UNVERIFIED[x]) for x in s.unverified)
                return self(
                    f"Не могу проверить {gaps}. Можно пропустить эти условия и продолжить по остальным. Что ещё важно для переезда?",
                    f"I can't verify {gaps}. You can skip those criteria. What else matters to you?",
                )
            return self(*PROMPTS[s.pending])
        if s.status == "compare":
            return self(
                "Сравнение готово. Профиль сохранён.",
                "Comparison ready. Your profile is unchanged.",
            )
        if s.status == "why_city":
            k = s.focus[0]
            row = result["rows"][k]
            if row["violations"]:
                reasons = " · ".join(self.reason(r) for r in row["violations"])
                if len(row["times"]) > 1:
                    reasons += self(". В течение года ", ". Across the year ") + " / ".join(
                        row["times"]
                    )
                return db[k]["label"] + " — " + reasons
            if row["score"] is None:
                return db[k]["label"] + self(" подходит по фильтрам.", " meets your filters.")
            rank = ids.index(k) + 1
            leader = ids[0]
            gaps = {
                f: v - row["contributions"][f]
                for f, v in result["rows"][leader]["contributions"].items()
            }
            strongest = max(row["contributions"], key=row["contributions"].get)
            detail = self("Главный вклад — ", "Top contribution — ") + self.label(strongest)
            if rank > 1 and max(gaps.values()) > 0:
                detail = (
                    self("Главное отставание от ", "Largest gap vs ")
                    + db[leader]["city"]
                    + " — "
                    + self.label(max(gaps, key=gaps.get))
                )
            return f"{db[k]['label']} · #{rank}. {detail}."
        if not ids:
            return self(
                "Совпадений нет. Условия можно изменить вручную или выбрать компромисс.",
                "No matches. Edit the filters or choose a trade-off.",
            )
        n = len(ids)
        if result["profile"]["beach"]:
            examples = []
            for k in ids[:3]:
                kind, name, _ = BEACHES[k]
                detail = [self(*BEACH_LABELS[kind]).lower()]
                if "bike_pct" in result["rows"][k]["contributions"]:
                    detail.append(self.value("bike_pct", db[k]["bike_pct"]))
                if {"bike_pct", "bike_network"}.intersection(result["rows"][k]["contributions"]):
                    detail.append(
                        self.label("bike_network")
                        + " "
                        + self.value("bike_network", db[k]["bike_network"])
                    )
                examples.append(f"{db[k]['label']} — {name} ({', '.join(detail)})")
            lead = self(f"Подходят по фильтрам — {n}. ", f"{n} match your filters. ")
            if result["profile"]["budget_usd"]:
                cap = self.money(result["profile"]["budget_usd"])
                lead = self(
                    f"При лимите {cap} с учётом остальных условий подходят {n}. ",
                    f"With your {cap} cap and other filters, {n} match. ",
                )
            if any(w["feature"] == "transit_pct" for w in result["profile"]["preferences"]):
                lead += self(
                    "Порядок учитывает и общественный транспорт. ",
                    "Transit also affects the ranking. ",
                )
            if not result["rows"][ids[0]]["contributions"]:
                lead += self("По алфавиту. ", "In alphabetical order. ")
            return lead + ". ".join(examples) + "."
        if s.question:
            a, b = s.question["pair"]
            x, y = [db[k]["city"] for k in s.question["leaders"]]
            return self(
                f"Что важнее? При приоритете «{self.label(a)}» лидирует {x}, при «{self.label(b)}» — {y}.",
                f"Which matters more? {self.label(a)} puts {x} first, {self.label(b)} puts {y} first.",
            )
        if result["profile"]["interests"] and result["rows"][ids[0]]["contributions"]:
            examples = []
            for k in ids[:3]:
                row = result["rows"][k]
                f = max(
                    result["profile"]["interests"], key=lambda x: row["contributions"].get(x, 0)
                )
                card = CARDS[k][f]
                examples.append(f"{db[k]['label']} · {card['place']} — {card[self.lang]}")
            return (
                self(f"Подходят по фильтрам — {n}. ", f"{n} match the filters. ")
                + ". ".join(examples)
                + "."
            )
        if not result["profile"]["preferences"]:
            return self(
                f"Подходят {n} из 50. Список по алфавиту. Что важнее для выбора?",
                f"{n} of 50 match. Listed alphabetically. What should I prioritize?",
            )
        first = ids[0]
        main = max(
            result["rows"][first]["contributions"], key=result["rows"][first]["contributions"].get
        )

        def fact(k):
            v = result["rows"][k]["rent"] if main == "rent" else db[k][main]
            return db[k]["label"] + " — " + self.value(main, v)

        return (
            self(f"Подходят {n} из 50. ", f"{n} of 50 match. ")
            + self.label(main)
            + " · "
            + " / ".join(fact(k) for k in ids[:3])
            + "."
        )


@st.cache_data(show_spinner=False)
def outlines():
    topo = json.loads((ROOT / "data/raw/states-10m.json").read_bytes())
    # Show the contiguous US only, matching the catalog's geographic coverage.
    states = topo["objects"]["states"]
    states["geometries"] = [
        s for s in states["geometries"] if s["id"] not in ("02", "15") and int(s["id"]) <= 56
    ]
    return topo


def draw_map(t, db, r, selected):
    try:
        topology = alt.InlineData(
            values=outlines(), format=alt.TopoDataFormat(type="topojson", feature="states")
        )
    except (OSError, ValueError, KeyError):
        st.caption(
            t("Контур карты недоступен. Результаты в таблице.", "Map unavailable. See the table.")
        )
        return
    ids = r["ordered_ids"]
    featured = selected or (
        ids[:5] if r["profile"]["preferences"] or r["profile"]["interests"] else []
    )
    marks = []
    for k, c in db.items():
        row = r["rows"][k]
        group = 2 if k in featured else int(k in ids)
        marks.append(
            dict(
                x=c["station_lon"],
                y=c["station_lat"],
                label=c["label"],
                group=group,
                symbol=["cross", "circle", "diamond"][group],
                color=["#9caeac", "#158572", "#de652e"][group],
                size=[42, 78, 162][group],
                rent=(
                    t.money(row["rent"])
                    if row["rent"]
                    else t.money(c["rent_1br"]) + " / " + t.money(c["rent_2br"])
                ),
                jan=t.value("jan_f", c["jan_f"]),
                jul=t.value("jul_f", c["jul_f"]),
                station=c["station_name"],
                status=" · ".join(t.reason(v) for v in row["violations"])
                or t("Подходит", "Eligible"),
            )
        )
    base = alt.Chart(topology).mark_geoshape(fill="#dfeae4", stroke="#fafaf7", strokeWidth=1.5)
    pts = (
        alt.Chart(pd.DataFrame(marks).sort_values("group"))
        .mark_point(filled=True, stroke="#ffffff", strokeWidth=1.1, opacity=1)
        .encode(
            shape=alt.Shape("symbol:N", scale=None, legend=None),
            longitude="x:Q",
            latitude="y:Q",
            color=alt.Color("color:N", scale=None, legend=None),
            size=alt.Size("size:Q", scale=None, legend=None),
            tooltip=[
                alt.Tooltip(key + ":N", title=lbl)
                for key, lbl in [
                    ("label", t("Город", "City")),
                    ("status", t("Условия", "Criteria")),
                    ("rent", t("Аренда, ACS", "Rent, ACS")),
                    ("jan", t.label("jan_f")),
                    ("jul", t.label("jul_f")),
                    ("station", t("Станция", "Station")),
                ]
            ],
        )
    )
    chart = (
        (base + pts).project(type="albersUsa").properties(height=305).configure_view(stroke=None)
    )
    st.altair_chart(chart, width="stretch", theme=None)
    legend = [("#158572", t("Подходят", "Eligible")), ("#9caeac", t("Вне условий", "Excluded"))]
    if featured:
        legend.insert(
            0,
            ("#de652e", t("Выбрано", "Selected") if selected else t("Первая пятёрка", "Top five")),
        )
    st.html(
        '<div class="legend">'
        + "".join(
            f'<span><i style="background:{color}"></i>{label}</span>' for color, label in legend
        )
        + "</div>"
    )


def city_guide(t, db, k):
    for topic, label in STYLE_LABELS.items():
        card = CARDS[k][topic]
        st.markdown(f"**{t(*label)}** · [{card['place']}]({source(card)}) — {card[t.lang]}")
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


def chips(t, s, db, r):
    p = r["profile"]
    items = []
    if p["beach"]:
        items.append(t("Пляж · ", "Beach · ") + t(*BEACH_LABELS[p["beach"]]))
    if s.current.get("similar"):
        items.append("≈ " + db[s.current["similar"]["reference"]]["label"])
    if p["bedrooms"]:
        items.append(
            str(p["bedrooms"]) + t(" спальня" if p["bedrooms"] == 1 else " спальни", " BR")
        )
    if p["budget_usd"]:
        items.append("≤ " + t.money(p["budget_usd"]))
    if p["work"]:
        w = p["work"]
        items.append(
            w["start"]
            + " "
            + w["zone"].split("/")[-1].replace("_", " ")
            + " · ≥ "
            + w["earliest_local"]
        )
    items.extend(t.rule(w) + " ×" + str(w["weight"]) for w in p["preferences"])
    items.extend(t.label(k) + " · " + v for k, v in p["interests"].items())
    items.extend(
        t.label(b["feature"]) + op + t.value(b["feature"], b[key])
        for b in p["bounds"]
        for key, op in [("lower", " ≥ "), ("upper", " ≤ ")]
        if b[key] is not None
    )
    items.extend("− " + db[k]["label"] for k in p["exclude"])
    if items:
        st.html(
            '<div class="chips">'
            + "".join("<span>" + escape(x) + "</span>" for x in items)
            + "</div>"
        )


def fact_table(t, db, r, keys):
    records = []
    for k in keys:
        c, row = db[k], r["rows"][k]
        info = {
            t("Город", "City"): c["label"],
            t("Статус", "Status"): " · ".join(t.reason(x) for x in row["violations"])
            or t("Подходит", "Eligible"),
        }
        if r["profile"]["beach"]:
            info[t("Пляж", "Beach")] = BEACHES[k][1] if k in BEACHES else t("Нет данных", "Unknown")
        if row["score"] is not None:
            info[t("Балл", "Score")] = round(row["score"], 1) if not row["violations"] else None
        for b in (1, 2):
            info[f"{b} BR · ACS"] = t.money(c[f"rent_{b}br"]) + " ± " + t.money(c[f"moe_{b}br"])
        if row["times"]:
            info[t.label("work")] = " / ".join(row["times"])
        info.update({t.label(f): t.value(f, c[f]) for f in LABELS if f in c})
        for topic in STYLE_LABELS:
            card = CARDS[k][topic]
            info[t.label(topic)] = card["place"] + " · " + card[t.lang]
        info[t("Часовой пояс", "Time zone")] = c["tz"]
        info[t("Метеостанция", "Station")] = c["station_name"]
        records.append(info)
    df = pd.DataFrame(records)
    if len(keys) <= 4:
        df = df.set_index(t("Город", "City")).T.fillna("—").astype(str)
        st.dataframe(df, width="stretch", height="content")
    else:
        st.dataframe(df, width="stretch", hide_index=True, height=420)
