"""Build the CityMatch v1 reference data without network calls. Requires tzdata on Windows."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zoneinfo import ZoneInfo
from math import isfinite

DATA = Path(__file__).resolve().parents[1] / 'data'
RAW = DATA / 'raw'


def require(valid, label):
    if not valid:
        raise ValueError(label)


def read_json(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def climate(station):
    monthly = rows(RAW / (station + '.csv'))
    require(len(monthly) == 12 and {int(r['DATE']) for r in monthly} == set(range(1, 13)), station)
    require(all(r['STATION'] == station for r in monthly), station)
    monthly.sort(key=lambda r: int(r['DATE']))
    def values(col, lo, hi):
        data = [float(r['MLY-' + col]) for r in monthly]
        require(all(isfinite(v) and lo <= v <= hi for v in data), (station, col))
        return data
    temp = values('TAVG-NORMAL', -80, 135)
    first = monthly[0]
    return dict(station_name=first['NAME'], station_lat=float(first['LATITUDE']),
                station_lon=float(first['LONGITUDE']), jan_f=temp[0], jul_f=temp[6],
                precip_in=round(sum(values('PRCP-NORMAL', 0, 100)), 2),
                hot_days=round(sum(values('TMAX-AVGNDS-GRTH090', 0, 31)), 1),
                freeze_days=round(sum(values('TMIN-AVGNDS-LSTH032', 0, 31)), 1))


def extract(p, acs):
    key = '16000US' + p['place_id']
    official = acs['geography'][key]['name']
    name = "Urban Honolulu" if p["place_id"] == "1571550" else p["city"]
    require(official.startswith(name) and official.endswith(', ' + p['state']), official)
    ZoneInfo(p['tz'])
    data = acs['data'][key]
    def get(code, part='estimate'):
        v = data[code[:6]][part][code]
        require(v is not None and v >= 0 and int(v) == v, (key, code, part))
        return int(v)
    total = get('B08301001')
    onsite = total - get('B08301021')
    require(onsite > 0, key)
    out = dict(p, census_name=official, population=get('B01003001'))
    for b in (1, 2):
        code = 'B2503100' + str(b + 2)
        out[f'rent_{b}br'] = get(code)
        out[f'moe_{b}br'] = get(code, 'error')
        require(out[f'rent_{b}br'] > 0, key)
    for name, count, base in [('transit', get('B08301010'), onsite),
                              ('walk', get('B08301019'), onsite),
                              ('bike', get('B08301018'), onsite),
                              ('wfh', total - onsite, total)]:
        require(0 <= count <= base, (key, name))
        out[name + '_pct'] = round(count * 100 / base, 2)
    return dict(out, **climate(p['station']))


def main():
    places = rows(DATA / 'places.csv')
    require(len(places) == len({p['place_id'] for p in places}) > 0, 'places')
    # Neighboring cities may use the same NOAA station.
    topo = read_json(RAW / 'states-10m.json')
    require(topo['type'] == 'Topology' and len(topo['objects']['states']['geometries']) >= 50, 'map')
    result = []
    for i in range(0, len(places), 5):
        acs = read_json(RAW / f'acs{i}.json')
        require(acs['release']['id'] == 'acs2024_5yr', 'release')
        for p in places[i:i+5]:
            result.append(extract(p, acs))
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(result[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(result)
    raw = out.getvalue().encode('utf-8')
    (DATA / 'cities.csv').write_bytes(raw)
    print(len(result), 'cities;', len(result[0]), 'columns; SHA-256', hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
