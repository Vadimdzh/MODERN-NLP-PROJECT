"""Снимок ACS и NOAA для территорий и метеостанций из places.csv."""

import csv
import io
import tarfile
from pathlib import Path
from zoneinfo import ZoneInfo

from scripts.fetch_semantic import fetch

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
ACS = "https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/data/5YRData"
NOAA = "https://www.ncei.noaa.gov/data/normals-monthly/1991-2020/archive/us-climate-normals_1991-2020_v1.0.1_monthly_multivariate_by-station_c20230404.tar.gz"


def table(name, ids):
    path = RAW / f"{name}.dat"
    fetch(path, f"{ACS}/acsdt5y2024-{name}.dat", 500000)
    with path.open(encoding="utf-8-sig") as f:
        lines = (
            s for s in f if s.startswith("GEO_ID") or s.startswith("1600000US") and s[9:16] in ids
        )
        return {r["GEO_ID"][-7:]: r for r in csv.DictReader(lines, delimiter="|")}


def indicators(pop, rent, commute):
    data = {"population": int(pop["B01003_E001"])}
    for b in (1, 2):
        data[f"rent_{b}br"] = int(rent[f"B25031_E00{b+2}"])
        data[f"moe_{b}br"] = int(rent[f"B25031_M00{b+2}"])
    total = int(commute["B08301_E001"])
    onsite = total - int(commute["B08301_E021"])
    if min(data.values()) < 0 or not 0 < onsite <= total:
        raise ValueError(pop["GEO_ID"])
    for field, column in [("transit", 10), ("walk", 19), ("bike", 18), ("wfh", 21)]:
        base = total if field == "wfh" else onsite
        count = int(commute[f"B08301_E{column:03}"])
        if not 0 <= count <= base:
            raise ValueError((pop["GEO_ID"], field))
        data[field + "_pct"] = round(100 * count / base, 2)
    return data


def climate(months):
    months.sort(key=lambda r: int(r["DATE"]))
    if [int(m["DATE"]) for m in months] != list(range(1, 13)):
        raise ValueError("Incomplete station")
    first = months[0]

    def values(col, lo, hi):
        data = [float(r["MLY-" + col]) for r in months]
        if not all(lo <= v <= hi for v in data):
            raise ValueError((first["STATION"], col))
        return data

    temp = values("TAVG-NORMAL", -80, 135)
    return dict(
        station_name=first["NAME"],
        station_lat=float(first["LATITUDE"]),
        station_lon=float(first["LONGITUDE"]),
        jan_f=temp[0],
        jul_f=temp[6],
        precip_in=round(sum(values("PRCP-NORMAL", 0, 100)), 2),
        hot_days=round(sum(values("TMAX-AVGNDS-GRTH090", 0, 31)), 1),
        freeze_days=round(sum(values("TMIN-AVGNDS-LSTH032", 0, 31)), 1),
    )


def stations(codes):
    path = RAW / "climate.tar.gz"
    fetch(path, NOAA, 20000000)
    result = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            code = Path(member.name).stem
            if code not in codes or not member.isfile() or not member.name.endswith(".csv"):
                continue
            body = archive.extractfile(member).read().decode("utf-8-sig")
            months = list(csv.DictReader(io.StringIO(body)))
            if any(row["STATION"] != code for row in months):
                raise ValueError(code)
            result[code] = climate(months)
    return result


def main():
    with (DATA / "places.csv").open(encoding="utf-8-sig", newline="") as src:
        places = list(csv.DictReader(src))
    ids = {p["place_id"] for p in places}
    if len(places) != len(ids):
        raise ValueError("Duplicate FIPS")
    acs = [table(name, ids) for name in ("b01003", "b25031", "b08301")]
    weather = stations({p["station"] for p in places})
    records = []
    for p in places:
        ZoneInfo(p["tz"])
        facts = indicators(*(t[p["place_id"]] for t in acs))
        records.append({**p, **facts, **weather[p["station"]]})
    with (DATA / "cities.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(len(records), "places,", len(weather), "stations")


if __name__ == "__main__":
    main()
