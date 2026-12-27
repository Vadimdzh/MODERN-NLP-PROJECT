"""Run from citymatch. No network by default. Independent expectations for single-key rankings."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evaluation"


def suite():
    return json.loads((OUT / "cases.json").read_bytes())


def check(db, s, e, r):
    names = {v["label"]: v for v in db.values()}
    focus = [db[k]["label"] for k in s.focus]
    ids = r["ordered_ids"]
    if s.error:
        return "error:" + s.error
    if "ask" in e:
        return "" if s.pending == e["ask"] and s.status == "ask" else "clarification"
    if s.status == "ask":
        return "blocked:" + s.pending
    if "compare" in e:
        return "" if s.status == "compare" and sorted(focus) == sorted(e["compare"]) else "compare"
    if "why" in e:
        if s.status != "why_city" or focus != [e["why"]]:
            return "why"
        return (
            ""
            if any(
                f == "rent" and v - bound == e["gap"]
                for f, _, v, bound in r["rows"][s.focus[0]]["violations"]
            )
            else "gap"
        )
    if s.status != ("similar" if "ref" in e else "search"):
        return "intent"
    if "saved" in e and (s.preview is None or s.state.get("budget_usd") != e["saved"]):
        return "preview"
    if "saved" not in e and s.preview is not None:
        return "unexpected_preview"
    p = r["profile"]
    if p.get("beach") != e.get("beach"):
        return "beach"
    if not set(e.get("notes", [])).issubset(getattr(s, "unverified", ())):
        return "missing_caveat"
    if not set(e.get("features", [])).issubset(w["feature"] for w in p["preferences"]):
        return "preferences"
    if e.get("work") and p["work"] != {
        "zone": "America/New_York",
        "start": "09:00",
        "earliest_local": "07:00",
    }:
        return "work"
    if p["bedrooms"] != e.get("beds") or p["budget_usd"] != e.get("cap"):
        return "rent_fields"
    col = f"rent_{e.get('beds',1)}br"
    beaches = json.loads((ROOT / "data/beaches.json").read_bytes())
    valid = [
        k
        for k, c in db.items()
        if c[col] <= e.get("cap", 10**9)
        and ("beach" not in e or (k in beaches and e["beach"] in ("any", beaches[k][0])))
        and (
            not e.get("work")
            or c["tz"]
            in (
                "America/New_York",
                "America/Chicago",
                "America/Denver",
                "America/Indiana/Indianapolis",
                "America/Detroit",
                "America/Boise",
            )
        )
        and c["population"] >= e.get("minpop", 0)
        and c["jan_f"] >= e.get("minjan", -100)
        and c["label"] not in (e.get("ref"), e.get("exclude"))
    ]
    if set(ids) != set(valid):
        return "eligibility"
    if "interests" in e:
        topics = set(e["interests"])
        if set(p.get("interests", {})) != topics:
            return "interests"
        features = set(e.get("features", []))
        # A mixed request must rank by the complete blend, not one legacy column.
        if any(set(r["rows"][k]["contributions"]) != topics | features for k in ids):
            return "components"
        if any(not any(r["rows"][k]["contributions"][t] > 0 for k in ids) for t in topics):
            return "missing_match"
        if any(r["rows"][a]["score"] < r["rows"][b]["score"] for a, b in zip(ids, ids[1:])):
            return "order"
    if "empty" in e:
        alternatives = r["alternatives"]
        return (
            ""
            if alternatives and alternatives[0]["patch"].get("budget_usd") == e["empty"]
            else "relaxation"
        )
    if "near" in e:
        f = e["near"]
        anchor = names[e["ref"]][f]
        valid.sort(key=lambda k: (abs(db[k][f] - anchor), db[k][col] if e.get("beds") else 0, k))
    elif "sort" in e:
        sign = -1 if e["sort"][0] == "+" else 1
        f = e["sort"][1:]
        valid.sort(key=lambda k: (sign * db[k][f], db[k][col] if e.get("beds") else 0, k))
    else:
        return ""
    return "" if ids[:3] == valid[:3] else "top3"


def run_case(db, case, lang, backend=None, session_type=None):
    if session_type is None:
        from agent import Session

        session_type = Session
    s = session_type()
    if case["expected"].get("work"):
        ex = json.loads((ROOT / "examples/acceptance.json").read_bytes())[0]
        s.local(db, "search", ex["args"])
    start = time.perf_counter()
    calls = []
    tokens = 0
    for message in case[lang].split("|"):
        s.turn(db, message, backend, lang)
        calls.extend(s.trace)
        tokens += s.tokens
        if s.error:
            break
    r = s.snapshot(db)
    elapsed = round(1000 * (time.perf_counter() - start), 2)
    reason = check(db, s, case["expected"], r)
    return dict(
        case=case["id"],
        lang=lang,
        ok=int(not reason),
        failure=reason,
        actions=" ".join(calls),
        status=s.status,
        topic=s.pending,
        eligible=r["eligible_count"] if s.status != "ask" else "",
        top3=(
            " | ".join(db[k]["label"] for k in r["ordered_ids"][:3])
            if s.status in ("similar", "search")
            else ""
        ),
        tokens=tokens,
        ms=elapsed,
    )


def save(rows, path):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", action="store_true", help="Use locally saved baseline")
    parser.add_argument("--cases", type=Path, default=OUT / "cases.json")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.before:
        import sys

        old = ROOT / "runs/v1-before"
        if not (old / "agent.py").is_file():
            raise SystemExit("Local baseline missing. See evaluation/before.csv.")
        sys.path.insert(0, str(old))
    from domain import load_catalog

    db = load_catalog(ROOT / "data/cities.csv")
    cases = json.loads(options.cases.read_bytes())
    rows = [run_case(db, c, lang) for c in cases for lang in ["ru", "en"]]
    save(rows, options.output or OUT / ("before.csv" if options.before else "after.csv"))
    for lang in ["ru", "en"]:
        rr = [r for r in rows if r["lang"] == lang]
        print(
            lang, sum(r["ok"] for r in rr), "/", len(rr), "median ms", median(r["ms"] for r in rr)
        )
        print(" ".join(r["case"] + ":" + r["failure"] for r in rr if r["failure"]))


if __name__ == "__main__":
    main()
