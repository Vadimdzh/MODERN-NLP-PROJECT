"""Join by place FIPS. NYC has boroughs only, so estimate using population weights."""

import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
BOROUGHS = ("3600500", "3659000", "3605170", "3662000", "3610022")


def build():
    with (DATA / "raw/bna.csv").open(encoding="utf-8-sig") as src:
        source = {
            r["census_fips_code"].zfill(7): r
            for r in csv.DictReader(src)
            if r["country"] == "United States" and r["year"] == "2026"
        }
    with (DATA / "places.csv").open(encoding="utf-8-sig") as src:
        rows = []
        for city in csv.DictReader(src):
            key = city["place_id"]
            codes = BOROUGHS if key == "3651000" else [key]
            records = [source[c] for c in codes]
            if any(r["state"] != city["state"] for r in records):
                raise ValueError(key)

            def value(col):
                weights = [int(r["census_population"]) for r in records]
                return round(
                    sum(w * float(r[col]) for w, r in zip(weights, records)) / sum(weights), 2
                )

            rows.append(
                [
                    key,
                    value("overall_score"),
                    value("recreation_parks"),
                    "boroughs" if len(codes) > 1 else "place",
                ]
            )
    with (DATA / "bna.csv").open("w", encoding="utf-8", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["place_id", "bike_network", "park_bike", "bna_scope"])
        w.writerows(rows)


if __name__ == "__main__":
    build()
