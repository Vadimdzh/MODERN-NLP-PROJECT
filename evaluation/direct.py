"""Проверка влияния инструментов. Обе стороны получают одну таблицу из 50 мест."""

import argparse
import csv
import io
import json
from pathlib import Path
from time import perf_counter

import httpx
from openai import OpenAI, APIError

from core.catalog import BEACHES, ROOT, load_catalog
from core.deepseek import MODEL
from . import dialogs, live

INSTRUCTION = """You recommend US cities. Use only the table supplied in the message.
For the user's request, count ALL eligible rows and rank them by the requested goal.
Return a JSON object with two keys: count (integer) and top (a list of up to 3 place_id
strings in best-first order, keeping leading zeros). If fewer than three qualify, return
all matches. You may include an optional work field for calculations before your answer.
Rent is monthly USD. Apply inclusive caps unless explicitly strict. A rent cap alone
does not change ranking. Resolve ties by cheaper rent when bedrooms were given, then by
ascending ID. For mild winters prefer higher jan_f, cool summer lower jul_f, less heat
lower hot_days. For cycling and bike lanes maximize bike_network, cycling to work bike_pct,
parks by bicycle park_bike, walking walk_pct, transit transit_pct. Use the beach types
in the beach column. earliest_NY09 is the earliest local time in 2027 for a 9 AM New York
start. Ignore wishes missing from the table. Use all requested filters. Avoid placeholders."""


def dataset():
    # Исходные 50 идентификаторов, значения из нового каталога.
    keys = json.loads((ROOT / "evaluation/history50/data/lifestyle.json").read_bytes())
    db = {k: c for k, c in load_catalog().items() if k in keys}
    assert len(db) == 50
    cases = live.cases()
    picked = {}
    for k, lang in live.panel():
        c = cases[k]
        if "sort" in c["expected"] and "|" not in c[lang]:
            picked.setdefault(k, lang)
    return db, [(cases[k], lang) for k, lang in picked.items()]


def table(db):
    from core.ranking import shifts

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    fields = [
        "rent_1br",
        "rent_2br",
        "population",
        "jan_f",
        "jul_f",
        "hot_days",
        "transit_pct",
        "walk_pct",
        "bike_pct",
        "bike_network",
        "park_bike",
    ]
    writer.writerow(["place_id", "city", "state", *fields, "beach", "earliest_NY09"])
    for k, c in db.items():
        writer.writerow(
            [
                k,
                c["city"],
                c["state"],
                *[c[f] for f in fields],
                "+".join(BEACHES.get(k, {})) or "none",
                min(shifts("America/New_York", "09:00", c["tz"])),
            ]
        )
    return out.getvalue()


def quality(db, case, top, count):
    ids = dialogs.expected_ids(db, case["expected"])
    exact = top == ids[:3]
    eligible = len(top) == len(ids[:3]) and len(set(top)) == len(top) and set(top) <= set(ids)
    return dict(
        correct_top=exact,
        correct_count=count == len(ids),
        eligible_top=eligible,
        both=exact and count == len(ids),
        expected_top=ids[:3],
        expected_count=len(ids),
    )


def direct(client, message):
    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=700,
        messages=[{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": message}],
        response_format={"type": "json_object"},
        extra_body={"thinking": {"type": "disabled"}},
        timeout=httpx.Timeout(15, connect=30),
    )
    reply = json.loads(response.choices[0].message.content)
    top = reply["top"]
    if not isinstance(top, list) or not all(isinstance(k, (str, int)) for k in top):
        raise ValueError("Invalid IDs")
    return [str(k).zfill(7) for k in top], int(reply["count"])


def experiment(path, limit):
    db, tasks = dataset()
    data = table(db)
    key = live.configured_key()
    if not key or limit < 1:
        raise SystemExit("Key and positive limit required")
    path.mkdir(parents=True, exist_ok=False)
    (path / "sample.csv").write_text(data, encoding="utf-8")
    (path / "plan.json").write_text(
        json.dumps(
            dict(
                model=MODEL,
                limit=limit,
                tasks=[[c["id"], l] for c, l in tasks],
                instruction=INSTRUCTION,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    meter = live.Meter(path / "requests.txt", limit)
    hooks = {"request": [meter.before], "response": [meter.after]}
    with httpx.Client(event_hooks=hooks, limits=httpx.Limits(keepalive_expiry=120)) as client, (
        path / "results.jsonl"
    ).open("x", encoding="utf-8") as out:
        plain = OpenAI(
            api_key=key, base_url="https://api.deepseek.com", http_client=client, max_retries=0
        )
        for i, (case, lang) in enumerate(tasks):
            ident = case["id"]
            order = ["direct", "current"] if i % 2 == 0 else ["current", "direct"]
            for method in order:
                if meter.used >= limit:
                    return
                top, count, error = [], None, ""
                start = perf_counter()
                if method == "direct":
                    meter.log = []
                    meter.tag = ident, lang, method, 1
                    try:
                        top, count = direct(plain, data + "\n" + case[lang])
                    except APIError:
                        error = "api"
                    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
                        error = "invalid"
                else:
                    row = live.run_one(db, case, lang, key, client, meter)
                    if row["steps"] and row["steps"][-1]["action"] == "search":
                        ids = row["steps"][-1]["ids"]
                        top, count = ids[:3], len(ids)
                    else:
                        error = row["failure"] or "no_result"
                ms = round(1000 * (perf_counter() - start))
                row = dict(
                    case=ident,
                    lang=lang,
                    method=method,
                    top=top,
                    count=count,
                    ms=ms,
                    failure=error,
                    calls=len(meter.log),
                    requests=meter.log,
                    **quality(db, case, top, count)
                )
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(ident, lang, method, error or row["both"], meter.used, flush=True)
                if error in {"key", "rate", "api", "limit"}:
                    return


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paid-limit", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    experiment(a.output, a.paid_limit)
