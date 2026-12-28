"""Обновляем две оценки PeopleForBikes только для проверенных совпадений."""

import csv
from pathlib import Path

from scripts.fetch_semantic import BNA_URL, fetch

DATA = Path(__file__).resolve().parents[1] / "data"
BOROUGHS = ("3600500", "3659000", "3605170", "3662000", "3610022")


def build():
    raw = DATA / "raw/bna.csv"
    fetch(raw, BNA_URL, 50000)
    with raw.open(encoding="utf-8-sig") as src:
        source = {
            r["census_fips_code"].zfill(7): r
            for r in csv.DictReader(src)
            if r["country"] == "United States" and r["year"] == "2026"
        }
    rows = []
    with (DATA / "places.csv").open(encoding="utf-8-sig") as src:
        for city in csv.DictReader(src):
            if city["bna_scope"] == "unknown":
                continue
            key = city["place_id"]
            codes = BOROUGHS if city["bna_scope"] == "boroughs" else [key]
            records = [source[c] for c in codes]
            if any(r["state"] != city["state"] for r in records):
                raise ValueError(key)

            def value(col):
                if len(records) == 1:
                    return round(float(records[0][col]), 2)
                weights = [int(r["census_population"]) for r in records]
                return round(
                    sum(w * float(r[col]) for w, r in zip(weights, records)) / sum(weights), 2
                )

            rows.append([key, value("overall_score"), value("recreation_parks")])
    with (DATA / "bna.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["place_id", "bike_network", "park_bike"])
        writer.writerows(rows)
    print(len(rows), "places with cycling data")


if __name__ == "__main__":
    build()
