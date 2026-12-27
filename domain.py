"""Deterministic city selection. All comparisons use the frozen catalog's units."""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import get_args
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import lifestyle

from contracts import Region, Feature, ProfilePatch, Similar

ROOT = Path(__file__).parent
FEATURES = get_args(Feature)
YEAR = 2027
VERSION = "us157-v12"
OPTIONAL_METRICS = {"snow_cm": 2000, "violent_rate": 100000, "pm25": 100000}
BEACHES = json.loads((ROOT / "data/beaches.json").read_bytes())


class Clarify(ValueError):
    def __init__(self, topic):
        self.topic = topic
        super().__init__(topic)


def load_catalog(path=ROOT / "data/cities.csv"):
    frame = pd.read_csv(path, dtype={"place_id": str})
    extended = pd.read_csv(ROOT / "data/extended.csv", dtype={"place_id": str, "county_fips": str})
    frame = frame.merge(extended, on="place_id", how="left", validate="one_to_one")
    if not (frame.region.isin(get_args(Region)).all() and frame.lat.between(-90,90).all()
            and frame.lon.between(-180,180).all()):
        raise ValueError("Invalid geography")
    # Avoid attributing a distant monitoring site to the city.
    frame.loc[frame.monitor_km > 50, "pm25"] = np.nan
    parks = pd.read_csv(ROOT / "data/parks.csv", dtype={"place_id":str})
    frame = frame.merge(parks, on="place_id", how="left", validate="one_to_one")
    # A shared distance threshold implements coast OR national park.
    frame["coast_or_park_km"] = np.minimum(frame.coast_km, frame.national_park_km)
    frame["pacific_state"] = frame.state.isin({"CA", "OR", "WA"}).astype(int)
    crime = pd.read_csv(ROOT / "data/crime.csv", dtype={"place_id": str})
    if set(crime.place_id) != set(frame.place_id):
        raise ValueError("Crime catalog mismatch")
    frame = frame.merge(crime, on="place_id", validate="one_to_one")
    bna = pd.read_csv(ROOT / "data/bna.csv", dtype={"place_id": str})
    frame = frame.merge(bna, on="place_id", how="left", validate="one_to_one")
    if (
        set(frame.place_id) != set(lifestyle.CARDS)
        or not frame[["bike_network", "park_bike"]].apply(lambda x: x.between(0, 100)).all().all()
    ):
        raise ValueError("Lifestyle catalog mismatch")
    demographics = pd.read_csv(ROOT / "data/demographics.csv", dtype={"place_id":str})
    votes = pd.read_csv(ROOT / "data/state_votes.csv")
    if set(frame.place_id) != set(demographics.place_id) or set(frame.state) != set(votes.state):
        raise ValueError("Community catalog mismatch")
    frame = frame.merge(demographics, on="place_id", validate="one_to_one")
    frame = frame.merge(votes, on="state", validate="many_to_one")
    if not (frame.gop_state == (frame.gop_votes > frame.dem_votes).astype(int)).all():
        raise ValueError("Inconsistent election results")
    numeric = [f for f in FEATURES if f != "rent"] + [
        "rent_1br",
        "rent_2br",
        "moe_1br",
        "moe_2br",
        "station_lat",
        "station_lon",
        "monitor_km",
    ]
    for field in ("city", "state", "tz", "place_id", "station", "station_name", *numeric):
        if field not in frame or (field not in OPTIONAL_METRICS and frame[field].isna().any()):
            raise ValueError(f"{path.name} · {field}")
    if (
        frame.empty
        or not frame.place_id.is_unique
        or not frame.place_id.str.fullmatch(r"\d{7}").all()
    ):
        raise ValueError(f"{path.name} · place_id")
    for f in numeric:
        values = pd.to_numeric(frame[f], errors="coerce")
        if f in OPTIONAL_METRICS:
            if not values.notna().any() or not values.dropna().between(0, OPTIONAL_METRICS[f]).all():
                raise ValueError(f"Invalid {f}")
            frame[f] = values.astype(object).where(values.notna(), None)
            continue
        if not np.isfinite(values).all() or (f.startswith("rent_") and values.min() <= 0):
            raise ValueError(f"{path.name} · {f}")
        frame[f] = values
    for z in frame.tz.unique():
        ZoneInfo(z)
    frame["label"] = frame.city + ", " + frame.state
    return frame.set_index("place_id").to_dict("index")


def pref(feature, direction, weight=2, target=None):
    return dict(feature=feature, direction=direction, weight=weight, target=target)


def minutes(s):
    h, m = map(int, s.split(":"))
    return h * 60 + m


@lru_cache(maxsize=256)
def shifts(zone, start, dest):
    """Check all dates, including gaps and repeated clock times, in employer's zone."""
    src, dst = ZoneInfo(zone), ZoneInfo(dest)
    first = datetime.fromisoformat(f"{YEAR}-01-01T{start}").replace(tzinfo=src)
    samples = {}
    for i in range((datetime(YEAR + 1, 1, 1) - datetime(YEAR, 1, 1)).days):
        local = first + timedelta(days=i)
        target = local.astimezone(dst)
        if (
            local.replace(fold=1).utcoffset() != local.utcoffset()
            or local.date() != target.date()
            or local.astimezone(timezone.utc).astimezone(src) != local
        ):
            raise Clarify("night")
        samples.setdefault(target.strftime("%H:%M"), local.date().isoformat())
    return dict(sorted(samples.items()))


def update(profile, call):
    state = {**profile, **call.patch.model_dump(exclude_unset=True)}
    if call.patch.interests is not None:
        merged = {**(profile.get("interests") or {}), **state["interests"]}
        state["interests"] = {k: v for k, v in merged.items() if v}
    if isinstance(call, Similar):
        state["similar"] = call.model_dump(include={"reference", "preserve", "cheaper_pct"})
    return state


def effective(db, state):
    base = {k: v for k, v in state.items() if k != "similar"}
    profile = ProfilePatch.model_validate(base).model_dump()
    profile["interests"] = {k: v for k, v in (profile["interests"] or {}).items() if v}
    for key in ("preferences", "bounds", "exclude"):
        profile[key] = profile[key] or []
    sim = state.get("similar")
    needs_rent = (
        profile["budget_usd"]
        or any(p["feature"] == "rent" for p in profile["preferences"])
        or sim
        and (sim["cheaper_pct"] or "rent" in sim["preserve"])
    )
    if needs_rent and not profile["bedrooms"]:
        raise Clarify("bedrooms")
    if sim:
        ref = db[sim["reference"]]
        rent = f"rent_{profile['bedrooms']}br"
        if sim["cheaper_pct"]:
            cap = ref[rent] * (100 - sim["cheaper_pct"]) // 100
            profile["budget_usd"] = min(cap, profile["budget_usd"] or cap)
        for f in sim["preserve"]:
            if f in OPTIONAL_METRICS and ref[f] is None:
                raise Clarify("unsupported")
            if not any(p["feature"] == f for p in profile["preferences"]):
                profile["preferences"].append(
                    pref(f, "near", target=ref[rent if f == "rent" else f])
                )
    return profile


def rank(db, state, *, only=None):
    p = effective(db, state)
    work, beds = p["work"], p["bedrooms"]
    rent = f"rent_{beds}br" if beds else None
    scale = {}
    for f in FEATURES:
        if f == "rent" and not beds:
            continue
        vals = [row[rent if f == "rent" else f] for row in db.values()]
        vals = [v for v in vals if v is not None]
        scale[f] = (min(vals), max(vals) - min(vals))
    preferences = [w for w in p["preferences"] if scale[w["feature"]][1]]
    matches = {topic: lifestyle.match(topic, query) for topic, query in p["interests"].items()}
    active = {k: scores for k, (scores, engine) in matches.items() if engine != "missing"}
    total = sum(w["weight"] for w in preferences) + 2 * len(active)
    rows, eligible, excluded = {}, [], {}
    # Keep catalog-wide scaling, but only evaluate the requested candidates.
    for key in db if only is None else only:
        city = db[key]
        violations, contributions = [], {}
        cost = city[rent] if beds else None
        if key in p["exclude"] or key == (state.get("similar") or {}).get("reference"):
            violations.append(("excluded", None, None, None))
        if p["state_code"] and city["state"] != p["state_code"]:
            violations.append(("state_code", None, city["state"], p["state_code"]))
        if p["region"] and city["region"] != p["region"]:
            violations.append(("region", None, city["region"], p["region"]))
        if p["beach"] and (key not in BEACHES or p["beach"] not in ("any", BEACHES[key][0])):
            violations.append(("beach", None, None, None))
        cap = p["budget_usd"]
        if cap and cost > cap:
            violations.append(("rent", "upper", cost, cap))
        for b in p["bounds"]:
            f = b["feature"]
            if city[f] is None:
                violations.append((f, "missing", None, None))
                continue
            if b["lower"] is not None and city[f] < b["lower"]:
                violations.append((f, "lower", city[f], b["lower"]))
            if b["upper"] is not None and city[f] > b["upper"]:
                violations.append((f, "upper", city[f], b["upper"]))
        times = shifts(work["zone"], work["start"], city["tz"]) if work else {}
        if times and min(times) < work["earliest_local"]:
            violations.append(("work", "lower", min(times), work["earliest_local"]))
        for w in preferences:
            f = w["feature"]
            low, span = scale[f]
            x = cost if f == "rent" else city[f]
            if x is None:
                if (f, "missing", None, None) not in violations:
                    violations.append((f, "missing", None, None))
                continue
            u = (x - low) / span
            if w["direction"] == "min":
                u = 1 - u
            if w["direction"] == "near":
                u = max(0, 1 - abs(x - w["target"]) / span)
            contributions[f] = 100 * u * w["weight"] / total
        for topic, values in active.items():
            contributions[topic] = 200 * values[key] / total
        rows[key] = dict(
            contributions=contributions,
            violations=violations,
            score=sum(contributions.values()) if total and not any(v[1] == "missing" for v in violations) else None,
            times=times,
            rent=cost,
            borderline=bool(cap and abs(cost - cap) <= city[f"moe_{beds}br"]),
        )
        if violations:
            excluded[key] = violations
        else:
            eligible.append(key)
    if total:
        eligible.sort(key=lambda k: (-rows[k]["score"], rows[k]["rent"] or 0, k))
    else:
        eligible.sort(key=lambda k: db[k]["label"])
    return dict(
        profile=p,
        engines={k: engine for k, (_, engine) in matches.items()},
        rows=rows,
        ordered_ids=eligible,
        eligible_count=len(eligible),
        excluded=excluded,
        scale=scale,
        snapshot=VERSION,
    )


def relaxations(db, state, result):
    if result["ordered_ids"]:
        return []
    found = {}
    for reasons in result["excluded"].values():
        if len(reasons) > 2 or any(r[1] == "missing" or r[0] in ("excluded", "beach", "region", "state_code", "gop_state") for r in reasons):
            continue
        patch, gap = {}, 0
        for f, side, actual, bound in reasons:
            if f == "work":
                patch["work"] = dict(state["work"], earliest_local=actual)
                gap += (minutes(bound) - minutes(actual)) / 1440
            else:
                gap += abs(bound - actual) / (result["scale"][f][1] or 1)
                if f == "rent":
                    patch["budget_usd"] = actual
                else:
                    bounds = patch.setdefault("bounds", [dict(b) for b in state["bounds"]])
                    next(b for b in bounds if b["feature"] == f)[side] = actual
        trial = rank(db, {**state, **patch})
        if trial["eligible_count"]:
            signature = tuple(reasons)
            found[signature] = dict(
                patch=patch,
                reasons=reasons,
                count=trial["eligible_count"],
                order=(len(reasons), gap, -trial["eligible_count"]),
            )
    return sorted(found.values(), key=lambda x: x["order"])[:3]


def prioritize(prefs, a, b):
    return [
        dict(w, weight=3 if w["feature"] == a else 1) if w["feature"] in (a, b) else w
        for w in prefs
    ]


def questions(db, state, result, answered=()):
    if len(result["ordered_ids"]) < 2:
        return []
    prefs = state.get("preferences") or []
    options = []
    for left, right in itertools.combinations(prefs, 2):
        a, b = sorted((left["feature"], right["feature"]))
        if left["weight"] != right["weight"] or left["weight"] != 2 or (a, b) in answered:
            continue
        x, y = [
            rank(db, dict(state, preferences=prioritize(prefs, i, j)))["ordered_ids"][:3]
            for i, j in [(a, b), (b, a)]
        ]
        value = 0.6 * (x[0] != y[0]) + 0.4 * (1 - len(set(x) & set(y)) / len(set(x) | set(y)))
        if value >= 0.25:
            options.append(dict(pair=(a, b), leaders=(x[0], y[0]), value=round(value, 4)))
    return sorted(options, key=lambda x: (-x["value"], x["pair"]))[:2]
