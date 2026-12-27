from pathlib import Path
import csv, requests, json, re, time
from concurrent.futures import ThreadPoolExecutor
from lxml import html
from urllib.parse import quote, unquote
from build_snapshot import DATA, RAW as R, rows

states = {
    c["state"]: c["state_full"]
    for c in rows(R / "bna.csv")
    if c["country"] == "United States"
}


def download(item):
    key, city, st, site = item
    path = R / "articles" / site / (key + ".json")
    if path.exists():
        return
    state = states[st]
    city = {
        "Boise City": "Boise",
        "Washington": "Washington, D.C.",
        "New York": "New York City",
    }.get(city, city)
    article = city + ", " + state if site == "wikipedia" else city + " (" + state + ")"
    for title in dict.fromkeys(
        [article, city] if site == "wikipedia" else [city, article]
    ):
        url = (
            "https://en."
            + site
            + ".org/wiki/"
            + quote(title.replace(" ", "_"), safe="(),.")
        )
        try:
            r = requests.get(
                url,
                timeout=22,
                headers={
                    "User-Agent": "CityMatch-HSE/1.0 (educational geography project)"
                },
            )
            if not r.ok:
                if r.status_code == 429:
                    time.sleep(8)
                    return
                print(r.status_code, url, flush=True)
                continue
            soup = html.fromstring(r.content.decode("utf8"))
            for tag in soup.xpath(
                '//table|//style|//script|//sup|//figure|//aside|//nav|//footer|//*[contains(@class,"mw-editsection")]'
            ):
                tag.drop_tree()
            content = max(
                soup.xpath('//*[contains(@class,"mw-parser-output")]') or [soup],
                key=lambda x: len(x.text_content()),
            )
            heading = "Introduction"
            parts = []
            for tag in content.xpath(".//h2|.//h3|.//p|.//li"):
                t = " ".join(tag.text_content().split())
                if tag.tag.startswith("h"):
                    heading = t
                    if re.match("References|External links|Further reading|Notes$", t):
                        break
                elif len(t) > 65 and (
                    tag.tag == "p" or site == "wikivoyage" and not tag.xpath(".//li")
                ):
                    parts.append([heading, t])
            lead = " ".join(t for h, t in parts[:5]).lower()
            if (
                len(parts) < 4
                or (
                    state.lower() not in lead
                    and state not in title
                    and city not in ("Washington, D.C.", "New York City")
                )
                or "may refer to" in lead[:160]
            ):
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(url=url, parts=parts)), encoding="utf8")
            return
        except requests.RequestException:
            continue
    print(site, key, city, flush=True)


if __name__ == "__main__":
    cities = [(c["place_id"], c["city"], c["state"]) for c in rows(DATA / "places.csv")]
    for site in ("wikipedia", "wikivoyage"):
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(download, [(*c, site) for c in cities]))
