"""Поиск по названию и штату. Совпадения из разных штатов всегда остаются отдельными."""

import json
import re
import unicodedata
from functools import lru_cache

from .catalog import ALIASES, DATA

STATES = json.loads((DATA / "states_ru.json").read_bytes())


def normalize(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    for word, short in (("saint", "st"), ("fort", "ft"), ("mount", "mt")):
        text = re.sub(rf"\b{word}\b", short, text)
    return "".join(ch for ch in text if ch.isalnum())


@lru_cache(maxsize=2048)
def city_names(key, city, state, state_name):
    names = {normalize(v) for v in [city, *ALIASES.get(key, [])]}
    return {
        n + s
        for n in names
        for s in ("", normalize(state), normalize(state_name), normalize(STATES[state]))
    }


def resolve_city(db, query):
    wanted = normalize(re.sub(r"\bштат\b", "", query, flags=re.I))
    matches = {
        key: c["label"]
        for key, c in db.items()
        if wanted in city_names(key, c["city"], c["state"], c["state_name"])
    }
    return dict(sorted(matches.items(), key=lambda item: item[1]))
