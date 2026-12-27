from build_extended import R, D, csv, zipfile, json, fetch, cf, math
from build_snapshot import rows, climate
import re


def choices():
    existing = rows(D / "places.csv")[:60]
    states = {c["state"] for c in existing}
    used = {c["city"] for c in existing}
    codes = set(re.findall(r"USW\d{8}", (R / "normals.html").read_text()))
    stations = [
        (s[:11], float(s[12:20]), float(s[21:30]))
        for s in (R / "stations.txt").read_text(encoding="utf8").splitlines()
        if s[:11] in codes
    ]
    gn = {
        (s[10], s[2]): s
        for line in zipfile.ZipFile(R / "points.zip").open("cities15000.txt")
        if b"\tUS\t" in line
        for s in [line.decode().split("\t")]
        if s[6] == "P" and s[11] and int(s[14]) > 20000
    }
    import openpyxl

    book = openpyxl.load_workbook(R / "Table8.xlsx", read_only=True)
    crime = {
        (r[0].rstrip("2"), r[1])
        for r in list(book.active.values)[4:]
        if r[3] is not None
    }
    result = []
    for c in sorted(
        rows(R / "bna.csv"), key=lambda c: -int(c["census_population"] or 0)
    ):
        st, name = c["state"], c["city"]
        s = gn.get((st, name))
        if (
            not s
            or name in used
            or st == "PR"
            or (c["state_full"], name) not in crime
            or not c["recreation_parks"]
            or c["country"] != "United States"
        ):
            continue
        lat, lon = map(float, s[4:6])
        candidates = sorted(
            (
                round(
                    math.hypot(
                        (lat - y) * 111, (lon - x) * 111 * math.cos(math.radians(lat))
                    ),
                    1,
                ),
                k,
            )
            for k, y, x in stations
        )
        if candidates[0][0] > 40:
            continue
        result.append(
            (
                st in states,
                c["census_fips_code"].zfill(7),
                name,
                st,
                s[17],
                candidates[0][1],
                candidates[0][0],
            )
        )
        states.add(st)
        used.add(name)
    return sorted(result, key=lambda r: r[0])[:115]


if __name__ == "__main__":
    a = choices()
    (R / "choices.json").write_text(json.dumps(a))
    print(len(a), ", ".join(c[2] + " " + c[3] for c in a))
