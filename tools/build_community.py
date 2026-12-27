"""Build the frozen city and state tables after tools/fetch_community.ps1."""

import csv
import json
from pathlib import Path

import openpyxl

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw/community"

# B03002: mutually exclusive categories, with Hispanic origin counted first.
GROUPS = {
    3: "white_nh_pct",
    4: "black_nh_pct",
    5: "native_nh_pct",
    6: "asian_nh_pct",
    7: "pacific_nh_pct",
    8: "other_nh_pct",
    9: "multiracial_nh_pct",
    12: "hispanic_pct",
}
# Multiple ancestries may be reported by the same person.
ORIGINS = {
    6: "arab",
    16: "armenian",
    36: "english",
    42: "german",
    49: "irish",
    51: "italian",
    61: "polish",
    64: "russian",
    92: "ukrainian",
}


def write(name, rows):
    with (DATA / name).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def elections(states):
    book = openpyxl.load_workbook(RAW / "fec.xlsx", read_only=True, data_only=True)
    sheet = list(book.active.values)
    headers = sheet[0]
    cols = [headers.index(label) for label in ("HARRIS", "TRUMP", "TOTAL VOTES")]
    results = []
    for row in sheet[1:52]:
        d, r, total = [row[i] for i in cols]
        assert total >= d + r and min(d, r) > 0 and d != r
        results.append(
            {
                "state": row[0],
                "dem_votes": d,
                "gop_votes": r,
                "total_votes": total,
                "dem_vote_pct": round(100 * d / total, 2),
                "gop_vote_pct": round(100 * r / total, 2),
                "gop_margin_pp": round(100 * (r - d) / total, 2),
                "gop_state": int(r > d),
            }
        )
    assert {v["state"] for v in results} == states and len(states) == 51
    for i, k in zip(cols, ("dem_votes", "gop_votes", "total_votes")):
        assert sum(v[k] for v in results) == sheet[52][i]
    return results


def batches(pattern, release):
    values = {}
    for path in sorted(RAW.glob(pattern)):
        doc = json.loads(path.read_bytes())
        assert doc["release"]["id"] == release
        for geo, tables in doc["data"].items():
            assert geo.startswith("16000US")
            key = geo[7:]
            assert key not in values or values[key] == tables
            values[key] = tables
    return values


def build():
    with (DATA / "cities.csv").open(encoding="utf-8-sig") as src:
        cities = list(csv.DictReader(src))
    votes = elections({c["state"] for c in cities})
    acs = batches("acs*.json", "acs2024_5yr")
    assert set(acs) == {c["place_id"] for c in cities}
    columns = json.loads((RAW / "acs0.json").read_bytes())["tables"]["B04006"][
        "columns"
    ]
    # Omit nested subgroups, "Other groups" and "Unclassified or not reported".
    origins = {
        k: v["name"].rstrip(":")
        for k, v in columns.items()
        if v["indent"] == 1 and int(k[-3:]) < 108
    }
    ancestry = []
    result = []
    for c in cities:
        key = c["place_id"]
        pop = int(c["population"])

        def count(table, n, key=key, pop=pop):
            v = acs[key][table]["estimate"][f"{table}{n:03}"]
            assert 0 <= v <= pop and int(v) == v
            return int(v)

        assert all(count(t, 1) == pop for t in ("B03002", "B04006", "B05002"))
        groups = {name: count("B03002", i) for i, name in GROUPS.items()}
        assert sum(groups.values()) == pop
        row = {
            "place_id": key,
            "foreign_born_pct": round(100 * count("B05002", 13) / pop, 2),
        }
        row.update({name: round(100 * n / pop, 2) for name, n in groups.items()})
        row["diversity_pct"] = round(
            100 * (1 - sum((n / pop) ** 2 for n in groups.values())), 2
        )
        for i, name in ORIGINS.items():
            row[name + "_ancestry_pct"] = round(100 * count("B04006", i) / pop, 2)
        raw_ancestry = acs[key]["B04006"]
        for code, label in origins.items():
            n = count("B04006", int(code[-3:]))
            ancestry.append(
                {
                    "place_id": key,
                    "code": code,
                    "ancestry": label,
                    "estimate": n,
                    "moe": int(raw_ancestry["error"][code]),
                    "share_pct": round(100 * n / pop, 2),
                }
            )
        result.append(row)
    write("demographics.csv", result)
    write("state_votes.csv", votes)
    write("ancestry.csv", ancestry)
    print(
        len(result),
        "cities,",
        len(votes),
        "jurisdictions",
    )


if __name__ == "__main__":
    build()
