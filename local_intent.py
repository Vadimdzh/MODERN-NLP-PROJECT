"""Small, transparent grammar for offline demos, not a substitute for the API."""

import re
import lifestyle
from domain import Clarify, pref

ALIASES = """сиэтл спокан портленд юджин сан-франциско лос-анджелес сан-диего сакраменто сан-хосе денвер колорадо-спрингс солт-лейк-сити бойсе финикс тусон лас-вегас альбукерке остин даллас хьюстон сан-антонио форт-уэрт чикаго миннеаполис мэдисон детройт колумбус индианаполис атланта нашвилл шарлотт роли чарлстон майами орландо тампа джексонвилл нью-йорк бостон филадельфия питтсбург провиденс вашингтон балтимор ричмонд портленд чаттануга эшвилл берлингтон канзас-сити""".split()
# Explicit keys keep aliases independent of row order.
CODES = """5363000 5367000 4159000 4123850 0667000 0644000 0666000 0664000 0668000 0820000 0816000 4967000 1608830 0455000 0477000 3240000 3502000 4805000 4819000 4835000 4865000 4827000 1714000 2743000 5548000 2622000 3918000 1836003 1304000 4752006 3712000 3755000 4513330 1245000 1253000 1271000 1235000 3651000 2507000 4260000 4261000 4459000 1150000 2404000 5167000 2360545 4714000 3702140 5010675 2938000""".split()
RU = dict(zip(CODES, ALIASES, strict=True))

GAPS = {
    "atmosphere": r"сказк|сказоч|уют|атмосфер|вайб|старин|архитектур|красив|architecture|fairy.?tale|magical|charm|co[sz]y|vibe|picturesque",
    "social": r"людей|много народу|знакомств|тусов|общени|друзей|people|social li|make friends|nightlife|night life",
    "schools": r"школ|school",
    "tax": r"\bналог|taxes|\btax\b",
    "health": r"медицин|health.?care",
    "jobs": r"ваканс|рынок труда|\bjobs?\b",
    "safety": r"преступ|безопас|safety|crime|\bsafe\b",
    "nature": r"\bгор(?:ы|ам|ах)\b|природ|mountains?|nature",
    "mobility": r"метро|без (?:машины|авто)|no car|without a car|car.free|subway|bike lanes|велодорож",
}


def gaps(text):
    return [k for k, pattern in GAPS.items() if re.search(pattern, text, re.I)]


def required_gap(text):
    unknown = set(gaps(text)) - {"atmosphere", "social"}
    if re.search(lifestyle.BIKE_NETWORK, text, re.I) and not re.search(
        "метро|subway|без машины|no car", text, re.I
    ):
        unknown.discard("mobility")
    return bool(
        unknown
        and re.search(r"обязательно|только |must\b|i need\b|require\b|only ", text, re.I)
        and not re.search("не обязательно|optional", text, re.I)
    )


def guard_interpretation(db, text, changes, state):
    """Social life and ambiance are not evidence of a preference for a large city."""
    if not isinstance(changes, dict):
        raise ValueError("Invalid patch")
    if not {"social", "atmosphere"}.intersection(gaps(text)) or re.search(
        r"населен|жител|размер|мегаполис|городок|(?:больш|маленьк|крупн)\w* город|population|residents|size|metropol|(?:small|big|large) (?:town|city)",
        text,
        re.I,
    ):
        return changes
    out = changes.copy()
    # For mixed, subjective requests, preserve explicit criteria and previous weights.
    # This avoids interpreting the same "vibe" as weather, population or nightlife.
    try:
        action, parsed = parse(db, text, state)
    except Clarify:
        action, parsed = "", {}
    if action == "search" and parsed["patch"].get("preferences"):
        out["preferences"] = parsed["patch"]["preferences"]
        if "beach" in parsed["patch"]:
            out["beach"] = parsed["patch"]["beach"]
    for field in ("preferences", "bounds"):
        if not isinstance(out.get(field), list):
            continue
        values = [x for x in out[field] if isinstance(x, dict) and x.get("feature") != "population"]
        values.extend(x for x in state.get(field) or [] if x["feature"] == "population")
        out[field] = values
    return out


def beach_filter(s, state):
    if re.search(r"без пляж|пляж\w* (?:больше )?не (?:важ|нуж)|drop (?:the )?beach|no beach", s):
        return {"beach": None}
    for kind, pattern in [
        ("ocean", r"океан|\bмор[ея]\b|морск\w* пляж|ocean|seaside"),
        ("lake", r"озер|lake"),
        ("river", r"речн\w* пляж|пляж.*рек[ие]|river beach"),
        ("bay", r"залив|\bbay\b"),
        ("any", r"пляж|beach"),
    ]:
        if re.search(pattern, s):
            if (
                kind == "ocean"
                and re.search(r"над океан|океанск\w* (?:скал|утес)|ocean (?:cliffs?|bluffs?)", s)
                and not re.search("пляж|beach", s)
            ):
                continue
            if (
                kind in ("lake", "bay")
                and not state.get("beach")
                and not re.search("пляж|beach", s)
            ):
                continue
            return {"beach": kind}
    return {}


def numeric_bounds(s, state):
    bounds = {b["feature"]: dict(b) for b in state.get("bounds") or []}
    changed = False
    for m in re.finditer(
        r"\b(от|не менее|как минимум|больше|свыше|до|не более|at least|above|over|up to|at most)\s+(\d+(?:[.,]\d+)?)\s*(тыс\w*|млн|миллион\w*|million|thousand|k\b|m\b)?",
        s,
    ):
        near = s[max(0, m.start() - 22) : m.start()] + " " + s[m.end() : m.end() + 15]
        if not re.search(r"населен|population|жител|residents|inhabitants", near) or re.search(
            r"долл|usd|\$|аренд", s[m.end() : m.end() + 6]
        ):
            continue
        scale = (
            1000 if (m[3] or "").startswith(("тыс", "k", "thousand")) else 1000000 if m[3] else 1
        )
        value = round(float(m[2].replace(",", ".")) * scale)
        side = "upper" if m[1] in ("до", "не более", "up to", "at most") else "lower"
        bounds.setdefault("population", {"feature": "population"})[side] = value + int(
            m[1] in ("больше", "свыше", "above", "over")
        )
        changed = True
        s = s[: m.start()] + " " * (m.end() - m.start()) + s[m.end() :]
    for m in re.finditer(
        r"(январ\w*|июл\w*|january|july)\s*(?:в среднем |average )?(не холоднее|от|at least|не выше|не жарче|at most|до)\s*([+-]?\d+(?:[.,]\d+)?)\s*°?\s*([cсf])\b",
        s,
    ):
        f = "jan_f" if m[1].startswith(("янв", "jan")) else "jul_f"
        v = float(m[3].replace(",", "."))
        side = "lower" if m[2] in ("не холоднее", "от", "at least") else "upper"
        bounds.setdefault(f, {"feature": f})[side] = v if m[4] == "f" else 32 + v * 1.8
        changed = True
    return s, {"bounds": list(bounds.values())} if changed else {}


def locations(db, text):
    s = text.lower().replace("-", " ")
    matches = []
    for k, city in db.items():
        name = city["city"].lower()
        alias = RU[k].replace("-", " ")
        found = re.search(
            r"\b(?:" + re.escape(name) + r"\b|" + re.escape(alias.rstrip("ая")) + r"[аеуыияю]?\b)",
            s,
        )
        if found:
            if name == "portland":
                states = re.findall(
                    r"(?:portland|портленд\w*)\s*,?\s*(?:в |in )?(or\b|me\b|oregon|maine|орегон\w*|мэн\w*)",
                    s,
                )
                if states and not any(
                    code.startswith(("or", "орегон")) == (city["state"] == "OR") for code in states
                ):
                    continue
            matches.append((found.start(), k))
    return [k for _, k in sorted(matches)]


def ambiguous(text):
    return bool(
        re.search(
            r"\b(?:portland|портленд\w*)\b(?!\s*,?\s*(?:в |in )?(?:OR\b|ME\b|oregon|maine|орегон|мэн))",
            text,
            re.I,
        )
    )


def parse(db, text, state):
    s = text.lower().replace("ё", "е").replace("−", "-")
    s = re.sub(r"(?<=\d)[, \u00a0\u202f](?=\d{3}\b)", "", s)
    has = lambda pattern: re.search(pattern, s)
    places = locations(db, s)
    if ambiguous(text):
        raise Clarify("city")
    if has(r"сравн|сопостав|compare|\bvs\b"):
        if not 2 <= len(places) <= 4:
            raise Clarify("compare")
        return "compare", {"places": places}
    if has(r"почему|зачем|why\b|what happened"):
        if len(places) != 1:
            raise Clarify("unknown")
        return "why_city", {"place": places[0]}
    missing = gaps(s)
    if required_gap(s):
        raise Clarify("unsupported")
    s, patch = numeric_bounds(s, state)
    patch.update(beach_filter(s, state))
    interests = lifestyle.extract(s, state)
    if interests:
        patch["interests"] = interests
    for n, words in [(1, "one|одн[ауой]+|1"), (2, "two|две|двумя|2")]:
        if has(r"\b(?:" + words + r")[ -]*(?:спаль|bed|br\b)"):
            patch["bedrooms"] = n
    if "bedrooms" not in patch and has(r"однушк|двушк|кабинет|home office"):
        raise Clarify("bedrooms")
    if has(r"₽|€|рубл|\bевро\b|euros?\b"):
        raise Clarify("budget")
    cash_text = re.sub(
        r"(?:зарабат\w*|зарплат\w*|salary|income|earn\w*|make)[:\s\w]{0,12}?\$?\s*\d+(?:k| тыс)?",
        "",
        s,
    )
    cash = re.search(
        r"(?:\$\s*|(?:до|максимум|не дороже|не выше|бюджет\w*|лимит\w*|rent|budget|under|up to|cap|limit)\s*(?:в |of |is |(?:it )?at )?)(\d{3,5})\b|(\d{3,5})\s*(?:долл|usd|\$)",
        cash_text,
    )
    prefs = []
    if has(
        r"без лимита|без бюджета|сним\w*.*(?:цен|лимит|аренд)|no budget|remove.*(?:budget|cap|rent limit)"
    ):
        patch["budget_usd"] = None
    elif cash:
        amount = int(cash[1] or cash[2])
        if has(r"around|about|около"):
            prefs.append(pref("rent", "near", target=amount))
        else:
            patch["budget_usd"] = amount - int(bool(has(r"\bunder\b|строго (?:меньше|дешевле)")))
    if has(r"не раньше|не ранее|earliest|before \d|начинаю|work starts|i start"):
        hours = re.findall(r"(?<!\d)([01]?\d|2[0-3])(?::([0-5]\d))?(?:\s*(?:am|утра)|\b)", s)
        if len(hours) < 2 or not has(r"нью[ -]йорк|new york|eastern|\bet\b") or has(r"\bpm\b"):
            raise Clarify("work")
        start, earliest = [f"{int(h):02}:{m or '00'}" for h, m in hours[-2:]]
        patch["work"] = dict(start=start, earliest_local=earliest, zone="America/New_York")
    if has(r"без графика|remove.*schedule"):
        patch["work"] = None
    similar = has(r"похож|аналог|similar") or (places and has(r"\bкак |\blike "))
    if similar:
        if len(places) != 1:
            raise Clarify("unknown")
        keep = []
        if has(r"климат|темпер|погод|climate|weather|temperature"):
            keep += ["jan_f", "jul_f"]
        if has(r"транспорт|transit"):
            keep.append("transit_pct")
        if has(r"населен|population|size"):
            keep.append("population")
        if not keep:
            raise Clarify("preserve")
        pct = has(r"(\d{1,2})\s*(?:%|процент|percent)")
        return "similar", dict(
            patch=patch,
            reference=places[0],
            preserve=keep,
            cheaper_pct=int(pct[1]) if pct else None,
            preview=bool(has(r"what if|не сохраня|preview")),
        )
    for pattern, feature, direction in [
        ("общественн|транспорт|transit|public transport", "transit_pct", "max"),
        (r"пешком|пеши\w*|пешая|walk", "walk_pct", "max"),
        (r"велосип|\bвелик(?:е|ом|и)?\b|велопрогул|bik|cycl", "bike_pct", "max"),
        ("мягк.*зим|тепл.*зим|теплее|mild winter|warm.*winter", "jan_f", "max"),
        ("прохлад.*лет|летом.*прохлад|cool.*summer|summer.*cool", "jul_f", "min"),
        ("жар|hot days|heat", "hot_days", "min"),
        ("мороз|freezing", "freeze_days", "min"),
        ("дешев|недорог|эконом|низк.*аренд|cheap|afford|low(?:er)? rent", "rent", "min"),
        (
            r"мегаполис|\bбольш\w* город|\bкрупн\w* город|large(?:st)? city|big(?:gest)? city",
            "population",
            "max",
        ),
        (r"небольш\w* город|маленьк\w* город|small(?:est)? city", "population", "min"),
    ]:
        if has(pattern) and not any(w["feature"] == feature for w in prefs):
            prefs.append(pref(feature, direction, 3 if has("главн|rank by|priority") else 2))
    metric = lifestyle.cycling_metric(s)
    if metric:
        prefs = [w for w in prefs if w["feature"] != "bike_pct" or has("на работ|commut")]
        prefs.append(pref(metric, "max"))
    if "mobility" in missing and not any(
        p["feature"] in ("bike_pct", "walk_pct", "transit_pct", "bike_network", "park_bike")
        for p in prefs
    ):
        prefs.extend([pref("walk_pct", "max"), pref("transit_pct", "max")])
    if prefs:
        previous = {w["feature"]: w for w in state.get("preferences") or []}
        previous.update({w["feature"]: w for w in prefs})
        patch["preferences"] = list(previous.values())
    if has(r"исключ|исключи|exclude") and places:
        patch["exclude"] = sorted(set((state.get("exclude") or []) + places))
    if not patch and not missing:
        inferred = lifestyle.infer_topic(s)
        if inferred:
            patch["interests"] = {inferred: s[:300]}
    if not patch or (missing and set(patch) == {"bedrooms"}):
        raise Clarify("unsupported" if missing else "manual")
    return "search", dict(
        patch=patch,
        unverified=missing,
        preview=bool(has("а если|что,? если|а что.*будет|не сохраня|what if|preview")),
    )
