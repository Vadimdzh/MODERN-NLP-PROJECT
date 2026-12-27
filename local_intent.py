"""Small, transparent grammar for offline demos, not a substitute for the API."""

import re
import lifestyle
from domain import Clarify, pref

import json
from pathlib import Path
RU = json.loads((Path(__file__).parent/"data/aliases.json").read_bytes())

GAPS = {
    "russian_community": r"русскоязычн\w*|говор\w* дома по-русски|russian[ -]speak(?:ers?|ing)",
    "go_clubs": r"игр\w* в го\b|клуб\w* (?:по )?го\b|круж\w* (?:по )?го\b|\bgo clubs?\b",
    "chinese_restaurants": r"китайск\w+ ресторан\w*|chinese restaurants?",
    "casinos": r"\bказино\b|\bcasinos?\b",
    "atmosphere": r"сказк|сказоч|уют|атмосфер|вайб|старин|архитектур|красив|architecture|fairy.?tale|magical|charm|co[sz]y|vibe|picturesque",
    "social": r"людей|много народу|знакомств|тусов|общени|друзей|people|social li|make friends|nightlife|night life",
    "schools": r"школ|school",
    "tax": r"\bналог|taxes|\btax\b",
    "health": r"медицин|health.?care",
    "family": r"с семь[её]й|для семьи|семейн\w* жизн|family life|with my family",
    "jobs": r"найти работу|зарплат|\bзп\b|ваканс|рынок труда|\bjobs?\b",
    "safety": r"преступ|безопас|safety|crime|\bsafe\b",
    "nature": r"\bгор(?:ы|ам|ах)\b|природ|mountains?|nature",
    "mobility": r"метро|без (?:машины|авто)|no car|without a car|car.free|subway|bike lanes|велодорож",
}


def gaps(text):
    return [k for k, pattern in GAPS.items() if re.search(pattern, text, re.I)]


def required_gap(text):
    text = re.sub(CRIME_PATTERN, "", text, flags=re.I)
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


REGION_PATTERN = {
    "Midwest": r"средн\w* запад\w*|midwest",
    "Northeast": r"северо[ -]восток\w*|northeast",
    "South": r"юг(?:е|а|у)?(?: сша)?|south(?:ern us)?",
    "West": r"запад(?:е|а|у)?(?: сша)?|west(?:ern us)?",
}

# First consume explicit bounds, so a distance or home price cannot become rent.
CRIME_PATTERN = r"(?:насильственн\w* )?преступност\w*|(?:violent )?crime(?: rate)?|безопасн\w* город\w*|safe cit(?:y|ies)"
NATIONAL_PARK = r"\b(?:национальн\w*\s+парк\w*|нацпарк\w*|national parks?)\b"


def normalize_budget(text):
    # Only expand k/к next to money or a rent/budget phrase, never population.
    def expand(m):
        context = text[max(0,m.start()-38):m.start()]
        if not (re.search(r"аренд|бюджет|rent|budget|\$\s*$",context,re.I) or
                re.match(r"\s*(?:долл|usd|\$)",text[m.end():],re.I)):
            return m[0]
        return str(round(float(m[1].replace(",","."))*1000))
    return re.sub(r"(?<![\w.,])(\d+(?:[.,]\d+)?)\s*[кk]\b",expand,text,flags=re.I)


EXTRA = [
    (r"этническ\w+ разнообраз\w*|расов\w+ разнообраз\w*|многонациональн\w*|diverse city|(?:ethnic|racial) diversity","diversity_pct","max"),
    (r"иммигрант\w*|родивш\w* за рубежом|immigrants?|foreign[ -]born","foreign_born_pct","max"),
    (r"латиноамерикан\w+|hispanics?|latinos?", "hispanic_pct", "max"),
    (r"азиат(?:ов|ы|ское население)|asians?|asian population","asian_nh_pct","max"),
    (r"афроамерикан\w+|чернокож\w+|black residents|african americans?", "black_nh_pct","max"),
    (r"бел(?:ое население|ых жителей)|white (?:population|residents)", "white_nh_pct","max"),
    (r"коренн\w+ американц\w*|native americans?", "native_nh_pct","max"),
    (r"коренн\w+ гавайц\w*|pacific islanders?", "pacific_nh_pct","max"),
    (r"нескольк\w+ рас|multiracial", "multiracial_nh_pct","max"),
    *[(rf"(?:{root})\w* происхождени\w*|{name} ancestry", name+"_ancestry_pct", "max")
      for name,root in {"russian":"русск|российск", "ukrainian":"украинск", "armenian":"армянск",
                        "arab":"арабск", "irish":"ирландск", "german":"немецк", "italian":"итальянск",
                        "polish":"польск", "english":"английск"}.items()],
    (NATIONAL_PARK, "national_park_km", "min"),
    (CRIME_PATTERN, "violent_rate", "min"),
    (r"медианн\w* доход\w*|доход домохозяйств\w*|household income", "income_usd", "max"),
    (r"стоимость жилья|цена дома|home value|home price", "home_usd", "min"),
    (r"арендн\w* нагрузк\w*|rent burden", "burden_pct", "min"),
    (r"безработиц\w*|unemployment", "unemployment_pct", "min"),
    (r"время в пути|дорог\w* на работу|время до работы|commute time", "commute_min", "min"),
    (r"домохозяйств\w* без авто|carless households", "carless_pct", "max"),
    (r"дол\w* удален\w*|много удаленщиков|remote workers|remote work share", "wfh_pct", "max"),
    (r"плотност\w*(?: населения)?|density", "density", "min"),
    (r"дней с осадками|дождливых дней|wet days|rainy days", "wet_days", "min"),
    (r"снег[а]?|снегопад\w*|снежн\w* зим\w*|snowfall|snowy winters?", "snow_cm", "max"),
    (r"амплитуд\w* температур\w*|смен\w* сезонов|temperature range", "amplitude_c", "max"),
    (r"высот[аеуы](?: над уровнем моря)?|elevation", "elevation_m", "max"),
    (r"до (?:берега|моря|океана)|морск\w* побереж\w*|coast distance|near the coast", "coast_km", "min"),
    (r"перепад высот|горист\w*|горн\w* рельеф|local relief|mountainous", "relief_m", "max"),
    (r"pm2[.,]5|чист\w* воздух\w*|clean air", "pm25", "min"),
    (r"природн\w* риск\w*|natural risk", "risk_score", "min"),
]


def extended_query(s, state):
    patch, prefs = {}, []
    if re.search(r"\b(?:любой штат|все штаты|any state|all states)\b", s):
        patch["state_code"] = None
    elif re.search(r"\b(?:аляск[аеуи]|alaska)\b", s) and not re.search(r"\b(?:кроме|исключи|except|outside|not in|не на)\s+(?:аляск|alaska)", s):
        patch.update(state_code="AK", region=None)
    else:
        for code, pattern in (("HI", r"гавай(?:и|ях|ев|ям|ями|ские острова)|hawai[ʻi’']?i"),
                              ("DE", r"делав[эе]р[ае]?|delaware"), ("KY", r"кентукки|kentucky")):
            if re.search(rf"\b(?:{pattern})\b", s) and not re.search(
                rf"\b(?:кроме|исключи|except|outside|not in|не на|не в)\s+(?:{pattern})\b", s
            ):
                patch.update(state_code=code, region=None)
                break
    if re.search(r"любой регион|все регионы|any region", s):
        patch["region"] = None
    else:
        for region, pattern in REGION_PATTERN.items():
            if re.search(rf"(?<![-\w])(?:{pattern})\b(?![- ](?:coast|побереж))", s):
                patch["region"] = region
                break
    bounds = {b["feature"]:dict(b) for b in state.get("bounds") or []}
    parties = {
        1: r"республиканск\w*(?: (?:парти\w*|штат\w*))?|республиканц\w*|(?:прав\w*|красн\w*|консервативн\w*) штат\w*|republican(?: party| state)?|gop|(?:red|right-leaning|conservative) states?",
        0: r"демократическ\w*(?: (?:парти\w*|штат\w*))?|демократ\w*|(?:лев\w*|син\w*|либеральн\w*) штат\w*|democrat(?:ic)?(?: party| state)?|(?:blue|left-leaning|liberal) states?",
    }
    for winner, pattern in parties.items():
        match = re.search(rf"\b(?:{pattern})\b", s)
        if not match:
            continue
        before = s[max(0,match.start()-35):match.start()]
        if re.search(r"(?:не|кроме|not|except)\s+$",before):
            winner = 1-winner
        if re.search(r"(?:только|обязательно|строго|only|must be)(?: in)?(?: a)?\s+$",before):
            bounds["gop_state"] = dict(feature="gop_state", lower=winner, upper=winner)
            patch["bounds"] = list(bounds.values())
            patch["preferences"] = [w for w in state.get("preferences") or [] if w["feature"] != "gop_state"]
        else:
            if "gop_state" in bounds:
                bounds.pop("gop_state")
                patch["bounds"] = list(bounds.values())
            weight = 1 if re.search(r"желательно|предпочтительно|ideally|preferably",before) else 2
            prefs.append(pref("gop_state","max" if winner else "min",weight))
        s = s[:match.start()] + " " + s[match.end():]
        break
    if re.search(r"колеблющ\w+ штат|swing state",s):
        prefs.append(pref("gop_margin_pp","near",target=0))
    for pattern, feature, direction in EXTRA:
        m = re.search(rf"\b(?:{pattern})\b", s)
        if not m:
            continue
        if feature == "violent_rate" and re.search(r"property|имуществен|краж|аварий", s):
            continue
        limit = re.match(r"\s*(до|от|не менее|не более|up to|at most|at least)\s*\$?\s*(\d+(?:[.,]\d+)?)\s*(тыс\w*|k\b)?", s[m.end():])
        if limit:
            side = "lower" if limit[1] in ("от","не менее","at least") else "upper"
            value = float(limit[2].replace(",", ".")) * (1000 if limit[3] else 1)
            bounds.setdefault(feature, {"feature": feature})[side] = value
            patch["bounds"] = list(bounds.values())
        else:
            before = s[max(0,m.start()-18):m.start()]
            if re.search(r"(?:мало|меньше|без|низк\w*|low|less|little|no)\s+$",before):
                direction = "min"
            elif re.search(r"(?:много|больше|высок\w*|high|more)\s+$", before):
                direction = "max"
            prefs.append(pref(feature,"min" if feature == "violent_rate" else direction))
        s = s[:m.start()] + " " + s[m.end() + (limit.end() if limit else 0):]
    return s, patch, prefs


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
            matches.append((found.start(),found.end(), k))
    return [k for a,b,k in sorted(matches) if not any(x<=a and y>=b and y-x>b-a for x,y,_ in matches)]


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
    places = locations(db, s.replace("фербанкс", "фэрбанкс"))
    if ambiguous(text):
        raise Clarify("city")
    comparing = has(r"сравн|сопостав|compare|\bvs\b")
    if comparing:
        if not 2 <= len(places) <= 4:
            raise Clarify("compare")
        state = {}
    if not comparing and has(r"почему|зачем|why\b|what happened"):
        if len(places) != 1:
            raise Clarify("unknown")
        return "why_city", {"place": places[0]}
    s, extra, prefs = extended_query(normalize_budget(s), state)
    missing = gaps(s)
    if required_gap(s):
        raise Clarify("unsupported")
    s, patch = numeric_bounds(s, {**state, **extra})
    patch = {**extra, **patch}
    patch.update(beach_filter(s, state))
    for gap in ("russian_community", "go_clubs", "chinese_restaurants", "casinos"):
        s = re.sub(GAPS[gap], " ", s)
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
        r"(?:\$\s*|(?:до|не более|максимум|не дороже|не выше|бюджет\w*|лимит\w*|rent|budget|under|up to|cap|limit)\s*(?:в |of |is |(?:it )?at )?)(\d{3,5})\b|(\d{3,5})\s*(?:долл|usd|\$)",
        cash_text,
    )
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
        (r"мягк.*зим|тепл.*зим|тепл\w* климат|warm climate|теплее|mild winter|warm.*winter", "jan_f", "max"),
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
    if re.search(r"найти работу|ищу работу|find (?:a )?job",s):
        prefs.append(pref("unemployment_pct","min"))
    if re.search(r"хорош\w* (?:зп|зарплат)|высок\w* (?:зп|зарплат)|high salary|good pay",s):
        prefs.append(pref("income_usd","max"))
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
        base = patch.get("preferences", state.get("preferences")) or []
        previous = {w["feature"]: w for w in base}
        previous.update({w["feature"]: w for w in prefs})
        patch["preferences"] = list(previous.values())
    if has(r"исключ|исключи|exclude") and places:
        patch["exclude"] = sorted(set((state.get("exclude") or []) + places))
    if comparing:
        return "compare", dict(places=places, patch=patch, unverified=missing)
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
