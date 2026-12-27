"""Extract bounded passages from CC BY-SA city articles. No generation or API at runtime."""

import json, re, csv, sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
FACETS = {
    "atmosphere": [
        (
            "architecture",
            "архитектура",
            r"architectur|art deco|gothic|victorian|skyscraper|historic building|brick|facade|façade|mansion",
        ),
        (
            "historic districts",
            "исторические кварталы",
            r"historic district|old town|historic center|historic downtown|historic landmark|colonial",
        ),
        (
            "streets and squares",
            "улицы и площади",
            r"pedestrian|boulevard|promenade|plaza|cobblestone|waterfront|main street|boardwalk",
        ),
        (
            "neighborhoods",
            "городские кварталы",
            r"downtown|neighbou?rhood|cityscape|skyline|residential|urban core",
        ),
    ],
    "social": [
        (
            "music and nightlife",
            "музыка и ночная жизнь",
            r"music|concert|jazz|nightlife|blues|nightclub|symphony|rock band|opera house",
        ),
        (
            "attractions",
            "достопримечательности",
            r"amusement|theme park|attraction|zoo\b|aquarium|planetarium|science cent|exhibit|observatory|landmark|entertainment|resort|historical site|sightseeing",
        ),
        (
            "arts and culture",
            "культура и искусство",
            r"museum|theat[er]|arts |gallery|festival|exhibition|ballet",
        ),
        (
            "food and markets",
            "кухня и рынки",
            r"restaurant|cuisine|farmers.{0,2} market|brewery|gastronom|food scene",
        ),
        (
            "sports and events",
            "спорт и мероприятия",
            r"sports|stadium|baseball|basketball|football|parade|tournament|championship|world series|hockey",
        ),
        (
            "campus and technology",
            "университеты и технологии",
            r"university campus|college town|research center|startup|tech hub|technology compan",
        ),
    ],
    "nature": [
        (
            "hiking and cycling",
            "походы и велопрогулки",
            r"hiking|trail|cycling|biking|skiing|camping",
        ),
        (
            "parks and forests",
            "парки и леса",
            r"\bparks?\b|forest|botanical|arboretum|wildlife|nature reserve",
        ),
        (
            "lakes and rivers",
            "водоёмы и побережье",
            r"\blake\b|\briver\b|kayak|beach|waterfall|seashore|ocean|bay\b|falls\b|marina\b",
        ),
        (
            "landscapes",
            "рельеф и ландшафты",
            r"mountain|desert|canyon|prairie|valley|hill[s ]|foothill|coastline",
        ),
    ],
}


def build():
    cards = json.loads((D / "lifestyle.json").read_bytes())
    passages = []
    original = set(list(cards)[:60]) | {k for k in cards if k.startswith("02") or k in {"1571550", "1514650", "1077580", "2146027"}}
    for i, c in enumerate(csv.DictReader((D / "cities.csv").open(encoding="utf8"))):
        k = c["place_id"]
        if k not in original:
            cards[k] = {}
        chunks = {}
        for site in ("wikipedia", "wikivoyage"):
            path = D / "raw/articles" / site / (k + ".json")
            if not path.exists():
                continue
            article = json.loads(path.read_bytes())
            for h, t in article["parts"]:
                if re.search(
                    "crime|politic|religion|demograph|transport|sister cit|public safety|notable people|climate|history|stay safe|sleep|contact|go next|by car|by plane|media|references|see also|bibliograph|government|districts of",
                    h,
                    re.I,
                ):
                    continue
                for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", t):
                    sent = re.sub(r"\s+", " ", sent).strip()
                    if not 50 <= len(sent) <= 450 or re.search(
                        r"http|☎|@|\d{3}[-. ]\d{4}|\$|closed permanently|ISBN|\.mw-|[{}]|coordinates:",
                        sent,
                    ):
                        continue
                    sent = re.sub(r"^-?\d{1,3}\.\d+-\d{1,3}\.\d+\s*", "", sent)
                    chunks.setdefault(
                        sent, dict(text=sent, section=h, url=article["url"])
                    )
        if not chunks:
            raise ValueError(f"No article text for {k}")
        for topic, facets in FACETS.items():
            hits = []
            for t, doc in chunks.items():
                scores = [len(re.findall(p, t, re.I)) for _, _, p in facets]
                if not max(scores):
                    continue
                idx = scores.index(max(scores))
                score = (
                    sum(scores)
                    + int(85 <= len(t) <= 260)
                    + 2 * int(len(re.findall(r"\b[A-Z][a-z]+", t)) >= 3)
                    + 2
                    * bool(
                        re.search(
                            "parks|culture|geography|art|recreation|architecture|see$|do$|music|cityscape|sport",
                            doc["section"],
                            re.I,
                        )
                    )
                )
                hits.append((score, idx, doc))
            hits.sort(key=lambda x: -x[0])
            selected = []
            for level in range(8):
                for f in range(len(facets)):
                    group = [x for x in hits if x[1] == f]
                    if len(group) > level:
                        selected.append(group[level])
            selected = selected[:24]
            for _, idx, doc in selected:
                passages.append(dict(city=k, topic=topic, facet=facets[idx][0], **doc))
            if k not in original:
                tags = list(dict.fromkeys(x[1] for x in selected))[:3]
                cards[k][topic] = dict(
                    place=c["city"] + ", " + c["state"],
                    url=selected[0][2]["url"] if tags else article["url"],
                    ru=", ".join(facets[j][1] for j in tags) or "недостаточно описаний",
                    en=", ".join(facets[j][0] for j in tags)
                    or "insufficient descriptions",
                )
    for name, obj in [("lifestyle", cards), ("passages", passages)]:
        (D / (name + ".json")).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    print(
        len(passages),
        Counter(p["topic"] for p in passages),
        len(set((p["city"], p["topic"]) for p in passages)),
    )


if __name__ == "__main__":
    build()
