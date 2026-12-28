"""Читаем готовые данные по семизначному коду города, включая ведущие нули."""

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BEACHES = json.loads((DATA / "beaches.json").read_bytes())
CARDS = json.loads((DATA / "lifestyle.json").read_bytes())


def load_catalog():
    cities = pd.read_csv(DATA / "cities.csv", dtype={"place_id": str})
    cycling = pd.read_csv(DATA / "bna.csv", dtype={"place_id": str})
    table = cities.merge(cycling, on="place_id", how="outer", validate="one_to_one")
    if len(table) != 50 or set(table.place_id) != set(CARDS) or not BEACHES.keys() <= CARDS.keys():
        raise ValueError("City IDs do not match")
    if table.isna().any().any() or not np.isfinite(table.select_dtypes("number")).all().all():
        raise ValueError("Missing or invalid city data")
    for field in ("bike_network", "park_bike"):
        if not table[field].between(0, 100).all():
            raise ValueError(field)
    for name in table.tz.unique():
        ZoneInfo(name)
    table["label"] = table.city + ", " + table.state
    return table.set_index("place_id").to_dict("index")
