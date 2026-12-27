from pathlib import Path
import requests, concurrent.futures as cf, csv

D = Path(__file__).resolve().parents[1] / "data"
R = D / "raw"
cities = list(csv.DictReader((D / "cities.csv").open(encoding="utf8")))


def fetch(job):
    name, url = job
    path = R / name
    if not path.exists():
        r = requests.get(
            url,
            timeout=60,
            headers={"User-Agent": "CityMatch-HSE/1.0 (educational geography project)"},
        )
        r.raise_for_status()
        if r.content[:1] == b"<":
            raise ValueError(f"Unexpected HTML for {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)


def collect():
    jobs = [
        (
            "coast.zip",
            "https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_coastline.zip",
        ),
        (
            "air.zip",
            "https://aqs.epa.gov/aqsweb/airdata/annual_conc_by_monitor_2024.zip",
        ),
    ]
    api = "https://api.censusreporter.org/1.0/"
    ids = ["16000US" + c["place_id"] for c in cities]
    for i in range(0, len(ids), 5):
        suffix = ",".join(ids[i : i + 5])
        jobs.append(
            (
                f"extended{i}.json",
                api
                + "data/show/acs2024_5yr?table_ids=B19013,B25077,B23025,B25070,B08201,B08013,B08301&geo_ids="
                + suffix,
            )
        )
        jobs.append((f"geo{i}.json", api + "geo/show/tiger2024?geo_ids=" + suffix))
    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, jobs))
    fetch(("points.zip", "https://download.geonames.org/export/dump/cities15000.zip"))
    for i in [0, 2000]:
        fetch(
            (
                f"nri{i}.json",
                "https://services9.arcgis.com/3Uashgo1dIULEkdu/ArcGIS/rest/services/National_Risk_Index/FeatureServer/1/query?where=1%3D1&outFields=STCOFIPS,RISK_SCORE&returnGeometry=false&f=json&orderByFields=OBJECTID&resultOffset="
                + str(i),
            )
        )


import zipfile, json, math
from PIL import Image
import numpy as np


def points():
    rows = [
        s.decode().split("\t")
        for s in zipfile.ZipFile(R / "points.zip").open("cities15000.txt")
        if b"\tUS\t" in s
    ]
    for c in cities:
        name = {"New York": "New York City", "Boise City": "Boise"}.get(
            c["city"], c["city"]
        )
        matches = [
            s for s in rows if s[10] == c["state"] and s[2] == name and s[6] == "P"
        ]
        assert len(matches) == 1, (name, len(matches))
        s = matches[0]
        yield (
            c,
            float(s[4]),
            float(s[5]),
            c["place_id"][:2] + (s[11] or {"New York City": "061"}[name]),
            s[0],
            int(s[15] or s[16]),
        )


def relief(lat, lon):
    # Terrarium zoom 8, 65536 pixels around the world.
    x = (lon + 180) / 360 * 65536
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) * 32768
    radius = 50 * 65536 / (40075 * math.cos(math.radians(lat)))
    values = []
    for i in range(int((x - radius) // 256), int((x + radius) // 256) + 1):
        for j in range(int((y - radius) // 256), int((y + radius) // 256) + 1):
            name = f"tiles/{i}/{j}.png"
            fetch(
                (
                    name,
                    "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/8/"
                    + name[6:],
                )
            )
            rgb = np.asarray(Image.open(R / name), dtype=float)
            z = rgb[:, :, 0] * 256 + rgb[:, :, 1] + rgb[:, :, 2] / 256 - 32768
            yy, xx = np.indices(z.shape)
            mask = (xx + 0.5 + i * 256 - x) ** 2 + (
                yy + 0.5 + j * 256 - y
            ) ** 2 <= radius**2
            values.extend(z[mask & (z > 0)])
    return round(np.ptp(np.percentile(values, [5, 95])))


import pandas as pd
import shapefile
from shapely.geometry import shape, Point
from shapely.ops import transform
from pyproj import Transformer

REGIONS = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA",
    "Midwest": "IN IL MI OH WI IA KS MN MO NE ND SD",
    "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID NM MT UT NV WY AK CA HI OR WA",
}


def build():
    def read(name):
        return json.loads((R / name).read_bytes())

    acs = {}
    land = {}
    for i in range(0, len(cities), 5):
        acs.update(read(f"extended{i}.json")["data"])
        for feature in read(f"geo{i}.json")["features"]:
            p = feature["properties"]
            land[p["geoid"]] = float(p["aland"]) / 1e6
    nri = {
        a["STCOFIPS"]: a["RISK_SCORE"]
        for i in (0, 2000)
        for row in read(f"nri{i}.json")["features"]
        for a in [row["attributes"]]
    }
    air = pd.read_csv(R / "air.zip", low_memory=False)
    air = air[
        (air["Parameter Code"] == 88101)
        & (air["Pollutant Standard"] == "PM25 Annual 2024")
        & (air["Completeness Indicator"] == "Y")
        & air["Event Type"].isin(["No Events", "Events Included"])
    ]
    import shapely

    lines = [
        shape(s.__geo_interface__)
        for s in shapefile.Reader(str(R / "coast.zip")).shapes()
        if s.bbox[0] < -60 and s.bbox[2] > -179 and s.bbox[1] < 73 and s.bbox[3] > 10
    ]
    coast = shapely.intersection(
        shapely.GeometryCollection(lines), shapely.box(-179, 10, -60, 73)
    )
    records = []
    for c, y, x, county, gid, elev in points():
        key = c["place_id"]
        if c["city"] == "Bridgeport" and county == "09120":
            county = "09001"  # Fairfield County in the older NRI geography
        code = "16000US" + key

        def v(table, n=1):
            value = acs[code]["B" + table]["estimate"][f"B{table}{n:03}"]
            assert value >= 0
            return value

        normals = pd.read_csv(R / (c["station"] + ".csv"))

        def annual(col):
            if col not in normals:
                return None
            vals = normals[col]
            assert len(vals) == 12 and vals.min() >= 0 and vals.notna().all()
            return vals.sum()

        snow = annual("MLY-SNOW-NORMAL")
        tr = Transformer.from_crs(
            4326, f"+proj=aeqd +lat_0={y} +lon_0={x} +datum=WGS84", always_xy=True
        )
        km = (
            shapely.transform(coast, tr.transform, interleaved=False).distance(
                Point(0, 0)
            )
            / 1000
        )
        dist = np.hypot(
            (air.Latitude - y) * 111,
            (air.Longitude - x) * 111 * math.cos(math.radians(y)),
        )
        nearest = air.loc[dist.idxmin()]
        pm = air[
            (air.Latitude == nearest.Latitude) & (air.Longitude == nearest.Longitude)
        ]["Arithmetic Mean"].mean()
        records.append(
            dict(
                place_id=key,
                region=next(
                    r for r, states in REGIONS.items() if c["state"] in states.split()
                ),
                lat=y,
                lon=x,
                geoname_id=gid,
                county_fips=county,
                income_usd=int(v("19013")),
                home_usd=int(v("25077")),
                burden_pct=100
                * sum(v("25070", n) for n in range(7, 11))
                / (v("25070") - v("25070", 11)),
                unemployment_pct=100 * v("23025", 5) / v("23025", 3),
                commute_min=v("08013") / (v("08301") - v("08301", 21)),
                carless_pct=100 * v("08201", 2) / v("08201"),
                density=int(c["population"]) / land[code],
                wet_days=annual("MLY-PRCP-AVGNDS-GE001HI"),
                snow_cm=snow * 2.54 if snow is not None else None,
                amplitude_c=np.ptp(normals["MLY-TAVG-NORMAL"].values) / 1.8,
                elevation_m=elev,
                coast_km=km,
                relief_m=relief(y, x),
                pm25=pm,
                monitor_km=dist.min(),
                risk_score=nri[county],
            )
        )
    df = pd.DataFrame(records)
    assert df.drop(columns="snow_cm").notna().all().all()
    df.round(2).assign(lat=df.lat, lon=df.lon).to_csv(D / "extended.csv", index=False)


if __name__ == "__main__":
    collect()
    build()
