from candidates import *


def select():
    a = json.loads((R / "choices.json").read_bytes())
    existing = rows(R / "proposed_places.csv")[:60]
    stations = []
    for f in R.glob("USW*.csv"):
        try:
            v = climate(f.stem)
            if not rows(f)[0].get("MLY-PRCP-AVGNDS-GE001HI"):
                continue
            stations.append((f.stem, v["station_lat"], v["station_lon"]))
        except (ValueError, KeyError):
            continue
    coords = {
        c["census_fips_code"].zfill(7): (
            float(c["census_latitude"]),
            float(c["census_longitude"]),
        )
        for c in rows(R / "bna.csv")
        if c["country"] == "United States" and c["census_latitude"]
    }
    valid = []
    for _, key, city, st, tz, station, d in a:
        if key in {c["place_id"] for c in existing} or city in (
            "Boise",
            "Lexington",
            "St. Louis",
        ):
            continue
        lat, lon = coords[key]
        dist, s = min(
            (
                math.hypot(
                    (lat - y) * 111, (lon - x) * 111 * math.cos(math.radians(lat))
                ),
                k,
            )
            for k, y, x in stations
        )
        if dist < 48:
            valid.append(dict(place_id=key, city=city, state=st, tz=tz, station=s))
    print(len(stations), len(valid), [c["city"] for c in valid])
    if len(valid) >= 90:
        with (R / "proposed_places.csv").open("w", newline="", encoding="utf8") as out:
            w = csv.DictWriter(out, fieldnames=existing[0], lineterminator="\n")
            w.writeheader()
            w.writerows(existing + valid[:90])


if __name__ == "__main__":
    select()
