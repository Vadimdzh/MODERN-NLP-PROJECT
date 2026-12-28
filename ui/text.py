"""Единицы измерения и короткие ответы из проверенных результатов."""

BEACH_LABELS = {
    "any": ("Любой пляж", "Any beach"),
    "ocean": ("Океан", "Ocean"),
    "bay": ("Залив", "Bay"),
    "lake": ("Озеро", "Lake"),
    "river": ("Река", "River"),
}

LABELS = {
    "network": ("Нет оценки велосети", "No bike network data"),
    "beach": ("Пляж", "Beach"),
    "cycling": ("Велосипед", "Cycling"),
    "priority": ("Приоритеты", "Priorities"),
    "atmosphere": ("Атмосфера и архитектура", "Atmosphere and architecture"),
    "social": ("Общение и события", "Social life and events"),
    "nature": ("Природа", "Nature"),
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

QUESTIONS = {
    "network": (
        "У этого города нет оценки велосети. Сравнить по доле поездок на велосипеде?",
        "No network rating here. Compare bike commute shares instead?",
    ),
    "beach": ("Какой пляж вам нужен?", "Which kind of beach do you want?"),
    "cycling": ("Что важнее для поездок на велосипеде?", "What matters most for cycling?"),
    "atmosphere": ("Какая атмосфера вам ближе?", "Which atmosphere do you prefer?"),
    "social": ("Как вам хочется общаться?", "What kind of social life do you prefer?"),
    "nature": ("Какая природа вам ближе?", "What kind of scenery do you prefer?"),
    "city": ("Уточните город и штат.", "Which city and state do you mean?"),
    "bedrooms": ("Сколько нужно отдельных спален, одну или две?", "One or two bedrooms?"),
    "work": (
        "Уточните дневное время начала, часовой пояс и самое раннее местное начало.",
        "Specify daytime hours, employer time zone and earliest local start.",
    ),
    "budget": ("Какой у вас лимит аренды в долларах США?", "What is your rent ceiling in USD?"),
    "constraint": ("Какое условие можно изменить?", "Which requirement can change?"),
    "preserve": ("В чём города должны быть похожи?", "Which features should be similar?"),
    "unknown": (
        "Какой город из каталога вы имели в виду?",
        "Which city in the catalog do you mean?",
    ),
    "unsupported": (
        "В каталоге нет этих данных. Какие другие условия учесть?",
        "The catalog lacks this information. Which other criteria should I use?",
    ),
}

ERRORS = {
    "key": ("Проверьте ключ DeepSeek.", "Check your DeepSeek key."),
    "api": (
        "DeepSeek недоступен. Повторите запрос позже.",
        "DeepSeek unavailable. Try again later.",
    ),
    "rate": ("Лимит DeepSeek. Повторите позже.", "DeepSeek rate limit. Try again later."),
    "limit": ("Исчерпан лимит вызовов за один ход.", "Call limit reached for this turn."),
    "invalid": (
        "Не удалось разобрать ответ модели. Уточните запрос.",
        "Invalid tool call. Please rephrase.",
    ),
}


class Text:
    def __init__(self, lang):
        self.lang = lang
        self.ru = lang == "ru"

    def __call__(self, ru, en):
        return ru if self.ru else en

    def label(self, feature):
        return self(*LABELS[feature])

    def city_count(self, n):
        if not self.ru:
            return f"{n} city" if n == 1 else f"{n} cities"
        suffix = "городов"
        if n % 100 not in range(11, 15):
            if n % 10 == 1:
                suffix = "город"
            elif n % 10 in (2, 3, 4):
                suffix = "города"
        return f"{n} {suffix}"

    def choice(self, topic, value):
        if topic == "beach":
            return self(*BEACH_LABELS[value])
        if topic in ("cycling", "priority"):
            return self("Равный вес", "Equal weights") if value == "equal" else self.label(value)
        return value

    def effect(self, option):
        parts = []
        for f, side, actual, bound in option.reasons:
            if side == "remove":
                parts.append(self("Снять фильтр «", "Remove “") + self.label(f) + self("»", "”"))
            elif side == "weight":
                parts.append(f"{self.label(f)} ×{bound} → ×{actual}")
            elif f == "rent":
                parts.append(
                    f"{self.money(bound)} → {self.money(actual)} (+{self.money(actual-bound)})"
                )
            else:
                parts.append(f"{self.label(f)} {self.value(f,bound)} → {self.value(f,actual)}")
        if option.position:
            parts.append(self("Место №", "Rank #") + str(option.position))
        return " · ".join([*parts, self.city_count(option.count)])

    def number(self, n, digits=0):
        s = f"{n:,.{digits}f}"
        return s.replace(",", " ").replace(".", ",") if self.ru else s

    def money(self, n):
        return "$" + self.number(n)

    def value(self, f, x):
        if x is None:
            return "—"
        v = x
        if self.ru and f in ("jan_f", "jul_f"):
            v = (x - 32) / 1.8
        if self.ru and f == "precip_in":
            v = x * 25.4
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
        if side == "date":
            return self(
                "Работа начнётся в другой календарный день",
                "The shift starts on a different local date",
            )
        if f in ("excluded", "network"):
            return self.label(f)
        op = ">" if side == "upper" else "<"
        diff = f" (+{self.money(actual-bound)})" if f == "rent" else ""
        return f"{self.label(f)} {self.value(f,actual)} {op} {self.value(f,bound)}{diff}"

    def conditions(self, agent):
        p = agent.result.profile
        if p.beach:
            yield (self("Пляж · ", "Beach · ") if p.beach != "any" else "") + self(
                *BEACH_LABELS[p.beach]
            )
        if agent.current.get("similar"):
            yield "≈ " + agent.db[agent.current["similar"]["reference"]]["label"]
        if p.bedrooms:
            yield str(p.bedrooms) + self(" спальня" if p.bedrooms == 1 else " спальни", " BR")
        if p.budget_usd:
            yield "≤ " + self.money(p.budget_usd)
        if p.work:
            yield f"{p.work.start} {p.work.zone} · ≥ {p.work.earliest_local}"
        for item in p.preferences:
            goal = {"max": "↑", "min": "↓", "near": "≈ " + self.value(item.feature, item.target)}
            yield f"{self.label(item.feature)} {goal[item.direction]} ×{item.weight}"
        if p.interests:
            for topic, phrase in p.interests.model_dump(exclude_none=True).items():
                yield f"{self.label(topic)} · {phrase}"
        for rule in p.bounds:
            for op, limit in [(" ≥ ", rule.lower), (" ≤ ", rule.upper)]:
                if limit is not None:
                    yield self.label(rule.feature) + op + self.value(rule.feature, limit)
        for key in p.exclude:
            yield "− " + agent.db[key]["label"]

    def reply(self, agent):
        result = agent.result
        if agent.clarification:
            question = agent.clarification
            return question.question or self(*QUESTIONS[question.topic])
        if agent.trace[-1:] == ["tradeoffs"]:
            if agent.alternatives:
                title = (
                    self("Минимальный лимит аренды", "Minimum rent cap")
                    if agent.requested_more
                    else self("Самый заметный эффект", "Largest effect")
                )
                return title + " · " + self.effect(agent.alternatives[0])
            if agent.requested_more:
                if not result.profile.budget_usd:
                    return self(
                        "Сначала укажите бюджет и число спален.",
                        "Set rent and bedroom count first.",
                    )
                return self(
                    "Одного повышения бюджета недостаточно.",
                    "A rent increase alone cannot add that many cities.",
                )
            return self(
                "Снятие одного фильтра не добавит городов.",
                "Removing a single filter won't add cities.",
            )
        if len(agent.focus) > 1:
            return self(
                "Сравнение в таблице. Условия поиска сохранены.",
                "See the comparison table. Search criteria are unchanged.",
            )
        if agent.focus:
            key = agent.focus[0]
            row = result.rows[key]
            status = " · ".join(self.reason(v) for v in row.violations)
            if not status:
                status = self("Подходит", "Eligible")
                if row.score is not None:
                    status += f" · №{result.ids.index(key)+1} / {len(result.ids)}"
            if agent.alternatives:
                status += (
                    "\n" + self("Вариант", "Option") + " · " + self.effect(agent.alternatives[0])
                )
            elif row.violations:
                status += self(". Подходящего изменения не найдено.", ". No verified change found.")
            elif result.ids[0] != key and row.score is not None:
                status += self(
                    ". Изменение одного веса не поднимет город выше.",
                    ". No single weight improves this rank.",
                )
            return agent.db[key]["label"] + " · " + status
        if not result.ids:
            return self(
                "Совпадений нет. Какие условия можно смягчить?",
                "No matches. Which constraints can change?",
            )
        count = self("В подборке ", "Found ") + self.city_count(len(result.ids))
        if result.rows[result.ids[0]].score is None:
            return count + self(". Порядок по алфавиту.", ". Alphabetical order.")
        top = " · ".join(agent.db[k]["label"] for k in result.ids[:3])
        label = self(". Первая тройка — ", ". Top three — ") if len(result.ids) >= 3 else " — "
        return count + label + top + "."
