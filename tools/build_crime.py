"""FBI CIUS 2025 Table 8. Keep reported jurisdiction and denominator together."""

import csv
from pathlib import Path
import requests
import openpyxl

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
KEY = "_all/Table8.xlsx"
URL = "https://cde.ucr.cjis.gov/LATEST/s3/signedurl"
ALIASES = {
    "1608830": "Boise",
    "3240000": "Las Vegas Metropolitan Police Department",
    "4752006": "Metropolitan Nashville Police Department",
    "3712000": "Charlotte-Mecklenburg",
}


def build():
    path = RAW / "Table8.xlsx"
    if not path.exists():
        link = requests.get(URL, params={"key": KEY}, timeout=30).json()[KEY]
        response = requests.get(link, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    book = openpyxl.load_workbook(path, read_only=True)
    rows = list(book.active.values)
    if rows[2][0] != "by State by City, 2025" or rows[3][3].split() != [
        "Violent",
        "crime",
    ]:
        raise ValueError("Expected 2025 Table 8. Check new release before rebuilding.")
    with (RAW / "bna.csv").open(encoding="utf-8-sig") as src:
        states = {
            c["state"]: c["state_full"]
            for c in csv.DictReader(src)
            if c["country"] == "United States"
        }
    result = []
    with (DATA / "places.csv").open(encoding="utf-8-sig") as src:
        for c in csv.DictReader(src):
            key = c["place_id"]
            agency = ALIASES.get(key, c["city"])
            state = states[c["state"]]
            matches = [
                r for r in rows[4:] if r[0] in (state, state + "2") and r[1] == agency
            ]
            if not matches:
                if key not in {"1253000", "1235000", "1514650"}:
                    raise ValueError((state, agency))
                result.append([key, "", "", "", ""])
                continue
            (row,) = matches
            pop, count = row[2:4]
            assert pop > 0 and count >= 0 and count == sum(row[4:8])
            result.append([key, agency, pop, count, round(count * 100000 / pop, 2)])
    with (DATA / "crime.csv").open("w", encoding="utf8", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            [
                "place_id",
                "fbi_agency",
                "fbi_population",
                "violent_count",
                "violent_rate",
            ]
        )
        w.writerows(result)


if __name__ == "__main__":
    build()
