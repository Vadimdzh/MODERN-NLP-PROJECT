"""Читаем числовые данные и связанные с ними карточки по семизначному FIPS."""

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BEACHES = json.loads((DATA / "beaches.json").read_bytes())
CARDS = json.loads((DATA / "lifestyle.json").read_bytes())
ALIASES = json.loads((DATA / "aliases.json").read_bytes())
BNA = ("bike_network", "park_bike")


def load_catalog():
    cities = pd.read_csv(DATA / "cities.csv", dtype={"place_id": str})
    cycling = pd.read_csv(DATA / "bna.csv", dtype={"place_id": str})
    ids = set(cities.place_id)
    if ids != set(CARDS) or ids != set(ALIASES) or not BEACHES.keys() <= ids:
        raise ValueError("City IDs do not match")
    if set(cycling.place_id) != set(cities.loc[cities.bna_scope != "unknown", "place_id"]):
        raise ValueError("Cycling coverage does not match")
    for frame in (cities, cycling):
        if frame.isna().any().any() or not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ValueError("Missing or invalid data")
    for field in BNA:
        if not cycling[field].between(0, 100).all():
            raise ValueError(field)
    for name in cities.tz.unique():
        ZoneInfo(name)

    table = cities.merge(cycling, on="place_id", how="left", validate="one_to_one")
    table["label"] = table.city + ", " + table.state
    # Неизвестный рейтинг не равен нулю. На остальных запросах город остаётся доступен.
    return table.set_index("place_id").sort_index().replace({np.nan: None}).to_dict("index")


def beach_for(key, kind="any"):
    beaches = BEACHES.get(key, {})
    return next(iter(beaches.values()), None) if kind in (None, "any") else beaches.get(kind)
