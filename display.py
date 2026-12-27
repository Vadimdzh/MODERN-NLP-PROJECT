"""Localize verified results. Never render HTML supplied by the LLM."""

import json
import re
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from domain import ROOT, BEACHES
from lifestyle import LABELS as STYLE_LABELS, CARDS, source

REGIONS = {"West": ("Запад","West"), "Midwest": ("Средний Запад","Midwest"),
           "South": ("Юг","South"), "Northeast": ("Северо-Восток","Northeast")}
BEACH_LABELS = {
    "any": ("Любой пляж", "Any beach"),
    "ocean": ("Океан", "Ocean"),
    "bay": ("Залив", "Bay"),
    "lake": ("Озеро", "Lake"),
    "river": ("Река", "River"),
}
UNVERIFIED = {
    "russian_community": ("размер русскоязычного сообщества", "Russian-speaking community size"),
    "go_clubs": ("количество клубов игры в го", "Go club count"),
    "chinese_restaurants": ("наличие китайских ресторанов", "Chinese restaurants"),
    "casinos": ("наличие казино", "casinos"),
    "politics": ("политические предпочтения", "political preferences"),
    "political_leaning": ("политическую ориентацию штата", "state political leaning"),
    "walkability": ("пешеходную инфраструктуру", "walking infrastructure"),
    "atmosphere": ("атмосферу города", "local atmosphere"),
    "social": ("общение и знакомства", "social life"),
    "schools": ("качество школ", "school quality"),
    "safety": ("безопасность", "safety"),
    "jobs": ("личную зарплату и конкретные вакансии", "individual salary and vacancies"),
    "family": ("насколько город подходит вашей семье", "individual family needs"),
    "nature": ("природу", "natural scenery"),
    "tax": ("налоги", "taxes"),
    "health": ("медицину", "healthcare"),
    "mobility": ("удобство передвижения", "ease of getting around"),
    "other": ("остальные пожелания", "other preferences"),
}

COMMUNITY_LABELS = {
    "foreign_born_pct": ("Родились за рубежом", "Foreign-born"),
    "diversity_pct": ("Разнообразие групп ACS", "ACS group diversity"),
    "hispanic_pct": ("Латиноамериканское происхождение · все расы", "Hispanic or Latino · any race"),
    "white_nh_pct": ("Белые · без латиноамериканцев", "White alone · non-Hispanic"),
    "black_nh_pct": ("Чернокожие · без латиноамериканцев", "Black alone · non-Hispanic"),
    "native_nh_pct": ("Коренные народы США и Аляски · без латиноамериканцев", "American Indian or Alaska Native alone · non-Hispanic"),
    "asian_nh_pct": ("Азиаты · без латиноамериканцев", "Asian alone · non-Hispanic"),
    "pacific_nh_pct": ("Коренные гавайцы и другие народы Океании · без латиноамериканцев", "Native Hawaiian or Pacific Islander alone · non-Hispanic"),
    "other_nh_pct": ("Другая раса · без латиноамериканцев", "Other race alone · non-Hispanic"),
    "multiracial_nh_pct": ("Несколько рас · без латиноамериканцев", "Two or more races · non-Hispanic"),
    "gop_state": ("Победитель в штате · 2024", "State winner · 2024"),
    "gop_margin_pp": ("Перевес республиканцев в штате, п. п.", "Republican margin in state, pp"),
    "dem_vote_pct": ("Демократы · штат, 2024", "Democratic vote · state, 2024"),
    "gop_vote_pct": ("Республиканцы · штат, 2024", "Republican vote · state, 2024"),
}
for origin, adjective in {
    "russian":"Русское", "ukrainian":"Украинское", "armenian":"Армянское",
    "arab":"Арабское", "irish":"Ирландское", "german":"Немецкое",
    "polish":"Польское", "italian":"Итальянское", "english":"Английское",
}.items():
    COMMUNITY_LABELS[origin+"_ancestry_pct"] = (adjective+" происхождение", origin.title()+" ancestry")


LABELS = {
    **STYLE_LABELS,
    **COMMUNITY_LABELS,
    "coast_or_park_km": ("До берега или нацпарка, км", "Coast or national park, km"),
    "pacific_state": ("Штат на западном побережье", "Pacific coast state"),
    "national_park_km": ("До границы нацпарка, км", "National park boundary, km"),
    "violent_rate": ("Насильственные преступления на 100 тыс. · FBI 2025", "Violent crimes per 100k · FBI 2025"),
    "income_usd": ("Доход домохозяйства, $/год", "Household income, $/yr"),
    "home_usd": ("Стоимость жилья, $", "Home value, $"),
    "burden_pct": ("Аренда ≥30% дохода, % арендаторов", "Rent ≥30% of income, % renters"),
    "unemployment_pct": ("Безработица, %", "Unemployment, %"),
    "commute_min": ("На работу, мин", "Commute, min"),
    "carless_pct": ("Домохозяйства без авто, %", "Carless households, %"),
    "density": ("Плотность, чел/км²", "Density, people/km²"),
    "wet_days": ("Дни с осадками", "Wet days"),
    "snow_cm": ("Снег за год, см (90/157)", "Annual snowfall, cm (90/157)"),
    "amplitude_c": ("Амплитуда температур, °C", "Annual temperature range, °C"),
    "elevation_m": ("Высота, м", "Elevation, m"),
    "coast_km": ("До морского берега, км", "Marine coast, km"),
    "relief_m": ("Перепад высот в радиусе 50 км, м", "Local relief within 50 km, m"),
    "pm25": ("PM2.5 за 2024, мкг/м³", "2024 PM2.5, µg/m³"),
    "risk_score": ("Природный риск округа, 0–100", "County natural risk, 0–100"),
    "bike_network": ("Велосеть", "Bike network"),
    "park_bike": ("На велосипеде до парков", "Cycling access to parks"),
    "rent": ("Аренда", "Rent"),
    "population": ("Население", "Population"),
    "transit_pct": ("Общ. транспорт", "Public transit"),
    "walk_pct": ("Пешком", "Walk"),
    "bike_pct": ("На работу на велосипеде", "Bike commutes"),
    "wfh_pct": ("Из дома", "Work from home"),
    "jan_f": ("Средняя температура января", "January mean temperature"),
    "jul_f": ("Средняя температура июля", "July mean temperature"),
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
    "invalid": ("Не удалось подтвердить параметры поиска. Повторите запрос или задайте условия в форме.", "Could not validate the search. Retry or use the filter editor."),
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
        if f in ("rent","home_usd","income_usd"):
            return self.money(v)
        if f in ("jan_f", "jul_f"):
            return self.number(v, 1) + self(" °C", " °F")
        if f == "gop_state":
            return self("Республиканцы", "Republicans") if v else self("Демократы", "Democrats")
        if f == "gop_margin_pp":
            return ("+" if v > 0 else "") + self.number(v,2) + self(" п. п.", " pp")
        if f.endswith("_pct"):
            return self.number(v, 2) + "%"
        if f == "precip_in":
            return self.number(v, 1) + self(" мм", " in")
        if f == "pacific_state":
            return self("Да","Yes") if v else self("Нет","No")
        if f in ("coast_or_park_km","national_park_km","violent_rate","pm25","risk_score","coast_km","commute_min","amplitude_c","snow_cm"):
            return self.number(v, 2)
        if f == "work":
            return v
        return self.number(v, 1 if f.endswith("days") else 0)

    def reason(self, reason):
        f, side, actual, bound = reason
        if side == "missing":
            return self.label(f) + self(" · нет данных", " · missing")
        if f == "gop_state":
            return self("В штате победили ", "State voted for ") + self.value(f, actual)
        if f == "state_code":
            return self(f"Другой штат · {actual}, нужен {bound}", f"Different state · {actual}, need {bound}")
        if f == "region":
            return self("Другой регион · ", "Different region · ") + self(*REGIONS[actual])
        if f == "beach":
            return self("Нужный тип пляжа не подтверждён", "Requested beach type unverified")
        if f == "excluded":
            return self.label(f)
        op = ">" if side == "upper" else "<"
        diff = f" (+{self.money(actual-bound)})" if f == "rent" else ""
        return f"{self.label(f)} {self.value(f,actual)} {op} {self.value(f,bound)}{diff}"

    def rule(self, p):
        f, d = p["feature"], p["direction"]
        if f == "gop_state":
            party = p.get("target") if d == "near" else int(d == "max")
            return self.value(f, party) + self(" · штат, 2024", " · state, 2024")
        suffix = {"min": "↓", "max": "↑", "near": "≈ " + self.value(f, p.get("target"))}[d]
        return f"{self.label(f)} {suffix}"

    def priority_label(self, profile, feature):
        pref = next(p for p in profile["preferences"] if p["feature"] == feature)
        direction = pref["direction"]
        if direction == "near":
            return self.label(feature) + self(" около ", " around ") + self.value(feature, pref["target"])
        options = {
            "gop_state": (("Победа демократов в штате", "A Democratic-voting state"), ("Победа республиканцев в штате", "A Republican-voting state")),
            "foreign_born_pct": (("Меньшая доля родившихся за рубежом", "Lower foreign-born share"), ("Большая доля родившихся за рубежом", "Higher foreign-born share")),
            "diversity_pct": (("Меньшее разнообразие населения", "Less diverse population"), ("Большее разнообразие населения", "More diverse population")),
            "gop_margin_pp": (("Больший перевес демократов", "A larger Democratic margin"), ("Больший перевес республиканцев", "A larger Republican margin")),
            "jan_f": (("Более прохладная зима", "Cooler winters"), ("Более тёплая зима", "Warmer winters")),
            "jul_f": (("Более прохладное лето", "Cooler summers"), ("Более жаркое лето", "Hotter summers")),
            "rent": (("Более низкая аренда", "Lower rent"), ("Более высокая аренда", "Higher rent")),
            "violent_rate": (("Меньше насильственных преступлений", "Less violent crime"), ("Больше насильственных преступлений", "More violent crime")),
            "unemployment_pct": (("Ниже безработица", "Lower unemployment"), ("Выше безработица", "Higher unemployment")),
            "coast_km": (("Ближе к морю", "Closer to the coast"), ("Дальше от моря", "Farther from the coast")),
            "national_park_km": (("Ближе к нацпарку", "Closer to a national park"), ("Дальше от нацпарка", "Farther from national parks")),
            "coast_or_park_km": (("Ближе к берегу или нацпарку", "Closer to the coast or a national park"), ("Дальше от берега и нацпарков", "Farther from both")),
            "pacific_state": (("Вне западного побережья", "Outside West Coast states"), ("Штат на западном побережье", "A West Coast state")),
        }
        if feature in options:
            return self(*options[feature][direction == "max"])
        if feature in COMMUNITY_LABELS and feature.endswith("_pct"):
            label = self.label(feature)
            if self.ru:
                return ("Меньшая доля" if direction == "min" else "Большая доля") + f" в группе «{label}»"
            return ("Lower share · " if direction == "min" else "Higher share · ") + label
        return self.label(feature) + (self(" ниже", " lower") if direction == "min" else self(" выше", " higher"))

    def priority_question(self, question, db, profile):
        a, b = question["pair"]
        x, y = question["leaders"]
        first, second = [self.priority_label(profile, f).lower() for f in (a, b)]
        lines = []
        if profile["bedrooms"]:
            lines.append(self("Учитываю аренду с одной спальней.", "Using one-bedroom rents.")
                         if profile["bedrooms"] == 1 else
                         self("Учитываю аренду с двумя спальнями.", "Using two-bedroom rents."))
        lines.append(self(f"Что для вас важнее — {first} или {second}?",
                          f"Which matters more to you, {first} or {second}?"))
        if x == y:
            city = db[x]["city"]
            lines.append(self(f"{city} лидирует в обоих случаях, но меняется состав первой тройки.",
                              f"{city} leads either way, but the top three change."))
        else:
            first_city, second_city = db[x]["city"], db[y]["city"]
            lines.append(self(f"В первом случае лидирует {first_city}, во втором — {second_city}.",
                              f"The first choice puts {first_city} first, the second puts {second_city} first."))
        months = [f for f in ("jan_f", "jul_f") if f in (a, b)]
        for key in dict.fromkeys((x, y)) if months else ():
            values = []
            for f in months:
                month = self("в январе", "in January") if f == "jan_f" else self("в июле", "in July")
                values.append(self.value(f, db[key][f]) + " " + month)
            lines.append(db[key]["city"] + self(" — в среднем ", " averages ") + self(" и ", " and ").join(values) + ".")
        return " ".join(lines)

    def response(self, s, db, result):
        answer = self.summary(s, db, result)
        if s.status != "search":
            return answer
        p = result["profile"]
        if s.question:
            if {"gop_state","gop_margin_pp"}.intersection(s.question["pair"]):
                if s.unverified:
                    missing = ", ".join(self(*UNVERIFIED.get(k,(k,k))) for k in s.unverified)
                    answer += self(f" Не оценивал {missing}.", f" Unverified preferences include {missing}.")
            return answer
        if p["beach"]:
            answer += self(
                " Есть сведения о пляжах в 17 из 157 городов.", " Beach data cover 17 of 157 cities."
            )
        if any(w["feature"] == "bike_pct" for w in p["preferences"]):
            answer += self(
                " Проценты показывают долю поездок на работу на велосипеде.",
                " Percentages show the bicycle commute share.",
            )
        if result["ordered_ids"] and p["interests"]:
            lead = result["ordered_ids"][0]
            if p["beach"]:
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
        if any(w["feature"]=="national_park_km" for w in p["preferences"]+p["bounds"]) and result["ordered_ids"]:
            city = db[result["ordered_ids"][0]]
            answer += self(f" Для {city['city']} ближайший нацпарк — {city['nearest_park']}, до границы по прямой {city['national_park_km']} км.", f" Nearest to {city['city']}: {city['nearest_park']}, {city['national_park_km']} km straight to its boundary.")
            if city["park_code"] == "HALE" and city["city"] == "Honolulu":
                answer += self(" Парк находится на другом острове, Мауи.", " The park is on another island, Maui.")
        unseen = set(s.unverified) - set(p["interests"])
        if any(w["feature"] in ("bike_network", "park_bike") for w in p["preferences"]):
            unseen.discard("mobility")
        if unseen:
            missing = ", ".join(self(*UNVERIFIED.get(k,(k,k))) for k in sorted(unseen))
            answer += self(
                f" Не оценивал {missing}.", f" Unverified preferences include {missing}."
            )
        if not s.remote and "nature" in p["interests"] and re.fullmatch(r"(?:хочу |люблю |важна |мне важна )?(?:природ[ауые]|nature)[.!?]?",p["interests"]["nature"].strip(),re.I):
            answer += self(" Что ближе: лесные тропы, горы, вода, городской парк или поездки в национальный парк?", " Do you prefer woodland trails, mountains, water, city parks or trips to a national park?")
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
                gaps = ", ".join(self(*UNVERIFIED.get(x,(x,x))) for x in s.unverified)
                return self(
                    f"Не могу проверить {gaps}. Можно пропустить эти условия и продолжить по остальным. Что ещё важно для переезда?",
                    f"I can't verify {gaps}. You can skip those criteria. What else matters to you?",
                )
            return self(*PROMPTS[s.pending])
        if s.status == "compare":
            p = result["profile"]
            names = ", ".join(db[k]["city"] for k in s.focus)
            parts = [self(f"Сравниваю {names}.", f"Comparing {names}.")]
            if not ids:
                parts.append(self("Ни один из этих городов не проходит все условия.",
                                  "None of these cities meets all the constraints."))
            elif result["rows"][ids[0]]["score"] is not None:
                top = db[ids[0]]["city"]
                parts.append(self(f"По сумме баллов лидирует {top}.", f"{top} has the highest overall score."))
                for w in p["preferences"]:
                    f = w["feature"]
                    if f not in result["rows"][ids[0]]["contributions"]:
                        continue
                    key = max(ids, key=lambda k: result["rows"][k]["contributions"][f])
                    val = result["rows"][key]["rent"] if f == "rent" else db[key][f]
                    value = self.value(f, val)
                    if f == "violent_rate":
                        value += self(" на 100 тыс. жителей", " per 100k residents")
                    parts.append(f"{self.priority_label(p, f)} — {db[key]['city']} ({value}).")
            if s.compare_rents:
                for beds in (1, 2):
                    key = min(s.focus, key=lambda k: db[k][f"rent_{beds}br"])
                    amount = self.money(db[key][f"rent_{beds}br"])
                    parts.append(self(f"Минимальная медиана аренды для {beds} BR — {db[key]['city']} ({amount}).",
                                      f"Lowest {beds} BR median rent — {db[key]['city']} ({amount})."))
            if result["excluded"]:
                parts.append(self("Причины исключения указаны в таблице.", "See the table for exclusions."))
            if "nature" in p["interests"] and result["engines"].get("nature") != "missing":
                parts.append(self("Природу сравниваю по описаниям. Данных о доле зелёных насаждений нет.",
                                  "Nature uses city descriptions. Green cover is unavailable."))
            gaps = set(s.unverified) - set(p["interests"])
            if any(w["feature"] == "violent_rate" for w in p["preferences"]):
                gaps.discard("safety")
            if gaps:
                parts.append(self("Не оценивал ", "Unverified preferences include ") +
                             ", ".join(self(*UNVERIFIED.get(x, (x,x))) for x in sorted(gaps)) + ".")
            return " ".join(parts)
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
        if s.question:
            return self.priority_question(s.question, db, result["profile"])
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
        if result["profile"]["interests"] and result["rows"][ids[0]]["contributions"]:
            examples = []
            for k in ids[:3]:
                row = result["rows"][k]
                f = max(
                    result["profile"]["interests"], key=lambda x: row["contributions"].get(x, 0)
                )
                card = CARDS[k][f]
                label = db[k]["label"]
                place = card["place"]
                title = label if label == place else f"{label} · {place}"
                examples.append(f"{title} — {card[self.lang]}")
            return (
                self(f"Подходят по фильтрам — {n}. ", f"{n} match the filters. ")
                + ". ".join(examples)
                + "."
            )
        if not result["profile"]["preferences"]:
            return self(
                f"Подходят {n} из {len(db)}. Список по алфавиту. Что важнее для выбора?",
                f"{n} of {len(db)} match. Listed alphabetically. What should I prioritize?",
            )
        first = ids[0]
        main = max(
            result["rows"][first]["contributions"], key=result["rows"][first]["contributions"].get
        )

        community = [w["feature"] for w in result["profile"]["preferences"] if w["feature"] in COMMUNITY_LABELS]
        if community:
            def details(k):
                c = db[k]
                facts = []
                for f in community[:3]:
                    val = self.value(f, c[f])
                    facts.append(val)
                return c["label"] + " — " + ", ".join(facts)
            return (self(f"Подходят {n} из {len(db)}. ", f"{n} of {len(db)} match. ")
                    + " · ".join(self.label(f) for f in community[:3]) + ". "
                    + " / ".join(details(k) for k in ids[:3]) + ".")

        def fact(k):
            v = result["rows"][k]["rent"] if main == "rent" else db[k][main]
            return db[k]["label"] + " — " + self.value(main, v)

        return (
            self(f"Подходят {n} из {len(db)}. ", f"{n} of {len(db)} match. ")
            + self.label(main)
            + " · "
            + " / ".join(fact(k) for k in ids[:3])
            + "."
        )


@st.cache_data(show_spinner=False)
def outlines():
    topo = json.loads((ROOT / "data/raw/states-10m.json").read_bytes())
    # Albers USA includes Alaska and Hawaii as insets. Keep all states and DC.
    states = topo["objects"]["states"]
    states["geometries"] = [
        s for s in states["geometries"] if int(s["id"]) <= 56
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
        row = r["rows"].get(k)
        group = 2 if k in featured else int(k in ids)
        marks.append(
            dict(
                x=c["lon"],
                y=c["lat"],
                label=c["label"],
                group=group,
                symbol=["cross", "circle", "diamond"][group],
                color=["#9caeac", "#158572", "#de652e"][group],
                size=[42, 78, 162][group],
                rent=(
                    t.money(row["rent"])
                    if row and row["rent"]
                    else t.money(c["rent_1br"]) + " / " + t.money(c["rent_2br"])
                ),
                jan=t.value("jan_f", c["jan_f"]),
                jul=t.value("jul_f", c["jul_f"]),
                station=c["station_name"],
                status=(" · ".join(t.reason(v) for v in row["violations"]) or t("Подходит", "Eligible"))
                if row else t("Вне сравнения", "Outside comparison"),
            )
        )
    base = alt.Chart(topology).mark_geoshape(fill="#dfeae4", stroke="#fafaf7", strokeWidth=0.9)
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


def city_guide(t, db, k, interests=None):
    for topic, label in STYLE_LABELS.items():
        card = CARDS[k][topic]
        st.markdown(f"**{t(*label)}** · [{card['place']}]({source(card)}) — {card[t.lang]}")
    st.caption(
        " · ".join(
            t.label(f) + " " + t.value(f, db[k][f])
            for f in ("bike_network", "park_bike", "bike_pct")
        )
    )
    for topic,query in (interests or {}).items():
        from retrieval import evidence
        doc = evidence(k,topic,query)
        if doc:
            site = "Wikivoyage" if "wikivoyage.org" in doc["url"] else "Wikipedia"
            st.caption(t("Ближайший фрагмент · ","Closest excerpt · ")+t.label(topic)+" · "+doc["section"]+" · "+site+" · CC BY-SA")
            st.text(doc["text"])
            st.link_button(t("Открыть источник","Source article"),doc["url"])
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
    if p["state_code"]:
        items.append(t("Штат · ", "State · ") + p["state_code"])
    if p["region"]:
        items.append(t(*REGIONS[p["region"]]))
    if p["beach"]:
        items.append(t("Пляж · ", "Beach · ") + t(*BEACH_LABELS[p["beach"]]))
    active = s.comparison if s.comparison is not None else s.current
    if active.get("similar"):
        items.append("≈ " + db[active["similar"]["reference"]]["label"])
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
        t("Победитель в штате · ", "State winner · ") + t.value("gop_state", int(b["lower"]==1))
        for b in p["bounds"] if b["feature"]=="gop_state" and (b["lower"]==1 or b["upper"]==0)
    )
    items.extend(
        t.label(b["feature"]) + op + t.value(b["feature"], b[key])
        for b in p["bounds"]
        for key, op in [("lower", " ≥ "), ("upper", " ≤ ")]
        if b[key] is not None and b["feature"]!="gop_state"
    )
    items.extend("− " + db[k]["label"] for k in p["exclude"])
    if items:
        st.html(
            '<div class="chips">'
            + "".join("<span>" + escape(x) + "</span>" for x in items)
            + "</div>"
        )


@st.cache_data(show_spinner=False)
def ancestry_table():
    table = pd.read_csv(ROOT / "data/ancestry.csv", dtype={"place_id":str})
    translations = json.loads((ROOT / "data/ancestry_ru.json").read_bytes())
    return table, translations


def community_overview(t, db, keys):
    """Use one denominator per bar. Only the eight B03002 groups partition the city."""
    groups = [
        ("hispanic_pct", "#b8642f", "Латиноамериканцы", "Hispanic or Latino"),
        ("white_nh_pct", "#287666", "Белые", "White"),
        ("black_nh_pct", "#5377ae", "Чернокожие", "Black"),
        ("asian_nh_pct", "#9164a2", "Азиаты", "Asian"),
        ("native_nh_pct", "#d0a537", "Коренные народы США и Аляски", "American Indian or Alaska Native"),
        ("pacific_nh_pct", "#45aab0", "Коренные гавайцы и другие народы Океании", "Native Hawaiian or Pacific Islander"),
        ("multiracial_nh_pct", "#a46a72", "Несколько рас", "Multiracial"),
        ("other_nh_pct", "#879592", "Другая раса", "Other"),
    ]
    with st.expander(t("Состав населения и выборы в штате", "Population and state election results")):
        table, translations = ancestry_table()
        local_name = lambda name: translations.get(name, name) if t.ru else name
        selected = st.selectbox(t("Происхождение по самоописанию · ACS 2020–2024", "Self-reported ancestry · ACS 2020–2024"),
            sorted(translations, key=local_name), index=None, format_func=local_name,
            placeholder=t("Три самые частые группы или выберите одну из 70", "Top three groups or pick one of 70"),
            key="ancestry-"+"-".join(keys))
        st.caption(t("Можно указать несколько вариантов происхождения. Список ACS охватывает часть групп. Категории на диаграмме ниже измеряются отдельно.",
                     "People may report multiple ancestries. ACS lists selected groups. The chart below uses separate categories."))
        st.caption(t("Население города · ACS 2020–2024. Латиноамериканцы всех рас выделены в одну группу. Остальные семь категорий её исключают.",
                     "City population · ACS 2020–2024. Hispanic residents of any race form one group. The other seven groups are non-Hispanic."))
        for k in keys:
            city = db[k]
            parts = []
            labels = []
            for field, color, ru, en in groups:
                value = city[field]
                label = escape(t(ru,en) + " " + t.number(value,2) + "%")
                parts.append(f'<span title="{label}" style="width:{value}%;background:{color}"></span>')
                if value:
                    labels.append(f'<span style="display:inline-block;margin-right:10px"><b style="color:{color}">■</b> {label}</span>')
            st.html(f'<b>{escape(city["label"])}</b><div style="display:flex;height:13px;border-radius:4px;overflow:hidden;margin:6px 0">{"".join(parts)}</div><small>{"".join(labels)}</small>')
            origins = table[table.place_id==k]
            if selected:
                entry = origins[origins.ancestry==selected].iloc[0]
                ancestry = f"{local_name(selected)} · {t.number(entry.share_pct,2)}% ({t.number(entry.estimate)} ± {t.number(entry.moe)})"
            else:
                ancestry = " · ".join(f"{local_name(row.ancestry)} {t.number(row.share_pct,2)}%"
                                      for row in origins.nlargest(3,"estimate").itertuples())
            st.caption(t("Происхождение · ", "Ancestry · ") + ancestry)
            votes = [t.label(f).split(" · ")[0] + " " + t.value(f,city[f]) for f in ("gop_vote_pct","dem_vote_pct")]
            st.caption(t("Выборы президента США · ", "US presidential vote · ") + city["state"] + " 2024 · " + " / ".join(votes))


def fact_table(t, db, r, keys):
    records = []
    for k in keys:
        c, row = db[k], r["rows"][k]
        info = {
            t("Город", "City"): c["label"],
            t("Ближайший нацпарк", "Nearest national park"): c["nearest_park"],
            t("Регион", "Region"): t(*REGIONS[c["region"]]),
            t("Широта, долгота", "Latitude, longitude"): f"{c['lat']}, {c['lon']}",
            t("До станции PM2.5, км","PM2.5 monitor, km"): t.number(c["monitor_km"],2),
            t("Территория FBI","FBI agency"): c["fbi_agency"] if c["violent_rate"] is not None else "—",
            t("Округ NRI, FIPS","NRI county FIPS"): c["county_fips"],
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
        p = r["profile"]
        priority = [t("Город", "City"), t("Статус", "Status"), t("Балл", "Score")]
        for w in p["preferences"] + p["bounds"]:
            f = w["feature"]
            priority.append(f"{p['bedrooms']} BR · ACS" if f == "rent" else t.label(f))
            if f in ("gop_state","gop_margin_pp"):
                priority.extend(t.label(k) for k in ("gop_state","gop_vote_pct","dem_vote_pct","gop_margin_pp"))
            if f == "jan_f":
                priority.append(t.label("jul_f"))
        priority.extend(t.label(k) for k in p["interests"])
        df = df[[col for col in dict.fromkeys(priority + list(df)) if col in df]]
        df = df.set_index(t("Город", "City")).T.fillna("—").astype(str)
        st.dataframe(df, width="stretch", height="content")
    else:
        st.dataframe(df, width="stretch", hide_index=True, height=420)


def explain_selection(t, db, result):
    """Show the same constraints, engines and contributions used by domain.rank."""
    p = result["profile"]
    ids = result["ordered_ids"]
    engines = result["engines"]
    filters = []
    if p["budget_usd"]:
        filters.append(f'{p["bedrooms"]} BR ≤ {t.money(p["budget_usd"])}')
    if p["state_code"]:
        filters.append(t("Штат · ", "State · ") + p["state_code"])
    if p["region"]:
        filters.append(t(*REGIONS[p["region"]]))
    if p["beach"]:
        filters.append(t("Пляж · ", "Beach · ") + t(*BEACH_LABELS[p["beach"]]))
    if p["work"]:
        filters.append(t("Рабочий график", "Work hours"))
    if p["exclude"] or p.get("similar"):
        filters.append(t("Исключённые города", "Excluded cities"))
    for b in p["bounds"]:
        f = b["feature"]
        if f == "gop_state":
            if b["lower"] == 1 or b["upper"] == 0:
                filters.append(t("Выборы в штате · ", "State vote · ") + t.value(f,int(b["lower"]==1)))
            continue
        for side, sign in (("lower"," ≥ "),("upper"," ≤ ")):
            if b[side] is not None:
                filters.append(t.label(f) + sign + t.value(f,b[side]))
    numeric = [t.rule(w) for w in p["preferences"]]
    methods = []
    if numeric:
        methods.append(t("показатели","metrics"))
    if "E5" in engines.values():
        methods.append(t("эмбеддинги E5 + поиск по словам","E5 embeddings + lexical search"))
    if "lexicon" in engines.values():
        methods.append(t("словарь без эмбеддингов","dictionary without embeddings"))
    ranking = " + ".join(methods) or t("по алфавиту", "alphabetical")
    st.markdown(t("**Отбор** · ", "**Filters** · ") + (" · ".join(filters) or t("без обязательных условий","no hard constraints")))
    st.markdown(t("**Порядок** · ", "**Order** · ") + ranking)
    if numeric:
        st.caption(" · ".join(numeric))
    for topic,engine in engines.items():
        name = {"missing": t("не учтено","not used"),"lexicon": t("словарь","dictionary"),"E5": "E5 + BM25"}[engine]
        st.text(f'{t.label(topic)} · {p["interests"][topic]} → {name}')
    used = {w["feature"] for w in p["preferences"]+p["bounds"]}
    if used.intersection({"gop_state", "gop_margin_pp"}):
        st.caption(t("Ориентир для штата — голоса на президентских выборах 2024 года. Перевес равен доле республиканцев минус доля демократов. В самом городе результат мог быть другим.",
                     "Statewide presidential vote in 2024. The margin is Republican minus Democratic vote share. City results may differ."))
    if any(f.endswith("_ancestry_pct") for f in used):
        st.caption(t("ACS 2020–2024 · происхождение по самоописанию. Один человек мог назвать несколько групп. Из происхождения нельзя определить язык дома или гражданство.",
                     "ACS 2020–2024 · self-reported ancestry. Multiple answers are possible. Neither language nor citizenship can be inferred."))
    if "diversity_pct" in used:
        st.caption(t("Разнообразие — вероятность того, что два независимо выбранных жителя относятся к разным группам из восьми категорий ACS.",
                     "Diversity is the probability that two independent draws fall in different groups across eight ACS categories."))
    if "pacific_state" in used:
        st.caption(t("Западное побережье · Калифорния, Орегон и Вашингтон. Учитывается весь штат.", "Pacific states · all of California, Oregon and Washington."))
    if "coast_or_park_km" in used:
        st.caption(t("Берём меньшее из расстояний по прямой до морского берега и до границы национального парка.", "Shorter straight-line distance to a marine coast or national park boundary."))
    if "national_park_km" in used:
        st.caption(t("NPS · расстояние по прямой до границы парка. Время в пути и доступность входов не проверены.", "NPS · straight line to park boundary. Travel time and entrances unverified."))
    if "nature" in engines:
        st.caption(t("«Природа» сравнивает тексты, включая городские парки. Для расстояния укажите «рядом с нацпарком».", "Nature includes urban parks in text. Ask for a nearby national park for distance."))
    if used.intersection({"income_usd","unemployment_pct"}):
        st.caption(t("Доход домохозяйства и безработица характеризуют город. Вакансии и личная зарплата неизвестны.", "Household income and unemployment describe the city. Individual pay and vacancies are unknown."))
    missing = sum(any(v[1]=="missing" for v in violations) for violations in result["excluded"].values())
    if missing:
        st.caption(t(f"Нет данных по выбранным критериям у {missing} городов.",f"Missing selected data for {missing} cities."))
    if ids and result["rows"][ids[0]]["score"] is not None:
        with st.expander(t("Из чего сложились баллы первой пятёрки", "Score breakdown for the top five")):
            for k in ids[:5]:
                row = result["rows"][k]
                st.markdown(f'**{db[k]["label"]} · {t.number(row["score"],1)} / 100**')
                for f, pts in row["contributions"].items():
                    if f in engines:
                        label = t("Текст", "Text") + " · " + t.label(f) + " (" + engines[f] + ")"
                    else:
                        value = row["rent"] if f=="rent" else db[k][f]
                        label = t.label(f) + " " + t.value(f,value)
                    st.text(label + "  →  +" + t.number(pts,1))
