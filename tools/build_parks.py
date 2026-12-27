"""Straight-line distance to authorized NPS boundaries, not entrances."""
from pathlib import Path
import json
import pandas as pd
import requests
import shapely
from pyproj import Transformer

D = Path(__file__).resolve().parents[1] / "data"
URL = "https://services1.arcgis.com/fBc8EJBxQRMcHlei/arcgis/rest/services/NPS_Land_Resources_Division_Boundary_and_Tract_Data_Service/FeatureServer/2/query"


def build():
    path = D / "raw/nps.geojson"
    if not path.exists():
        response = requests.get(URL, params=dict(where="1=1", outFields="UNIT_CODE,UNIT_NAME,UNIT_TYPE,STATE",
                                returnGeometry="true", outSR=4326, maxAllowableOffset=0.001, f="geojson"), timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    parks = {}
    for feature in json.loads(path.read_bytes())["features"]:
        props = feature["properties"]
        if props["UNIT_TYPE"] != "National Parks" and not props["UNIT_NAME"].startswith("New River Gorge National Park"):
            continue
        shape = shapely.from_geojson(json.dumps(feature["geometry"]))
        if props["STATE"] in ("AK", "HI") or shape.intersects(shapely.box(-125,24,-66,50)):
            parks[props["UNIT_CODE"]] = (props["UNIT_NAME"],shape)
    if len(parks) != 61:
        raise ValueError(f"Check 50-state park coverage: {len(parks)}")
    output = []
    for c in pd.read_csv(D/"extended.csv",dtype={"place_id":str}).itertuples():
        tr = Transformer.from_crs(4326,f"+proj=aeqd +lat_0={c.lat} +lon_0={c.lon} +datum=WGS84",always_xy=True)
        shapes = shapely.transform([s for name,s in parks.values()],tr.transform,interleaved=False)
        distances = shapely.distance(shapes,shapely.Point(0,0))
        i = distances.argmin()
        code = list(parks)[i]
        output.append(dict(place_id=c.place_id,park_code=code,nearest_park=parks[code][0],national_park_km=round(distances[i]/1000,1)))
    pd.DataFrame(output).to_csv(D/"parks.csv",index=False)


if __name__=="__main__":
    build()
