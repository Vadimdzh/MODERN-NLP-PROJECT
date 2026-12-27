"""Local search over short, bilingual city descriptions. No user text leaves this module."""

from pathlib import Path
from functools import lru_cache
import hashlib
import json
import re
from urllib.parse import quote

import numpy as np

DATA = Path(__file__).parent / "data"
MODEL = DATA / "raw/e5"
CARDS = json.loads((DATA / "lifestyle.json").read_bytes())
CITIES = sorted(CARDS)
TOPICS = ("atmosphere", "social", "nature")
LANGS = ("ru", "en")
INDEX = DATA / "lifestyle_e5.npz"
LABELS = {
    "atmosphere": ("Атмосфера и архитектура", "Atmosphere and architecture"),
    "social": ("Общение и события", "Social life and events"),
    "nature": ("Природа", "Nature"),
}
# Routing chooses the part of the description to search. E5 compares the user's
# actual wording to all cities. The editor accepts arbitrary text for each topic.
PATTERNS = {
    "atmosphere": r"сказк|сказоч|уют|атмосфер|вайб|старин|архитектур|красив|историч|небоскреб|замок|замки|брусчат|кирпич|фасад|улоч|викториан|ар-деко|пастельн|лофт|дизайн|мощен|старые дом|старый город|деревянн|готик|колониальн|architecture|fairy.?tale|magical|charm|co[sz]y|vibe|picturesque|historic|skyline|skyscraper|castle|cobble|loft|brick|victorian|old town|pastel|art deco|storybook|architecture",
    "social": r"людей|много народу|знаком|тусов|общени|друз|социальн|вечерин|ночн\w* жизн|концерт|фестивал|музык|джаз|блюз|\bрок\b|галере|выставк|театр|клуб|ярмарк|кантри|\bбар[ыах]?\b|танц|событи|движух|кипит жизнь|people|social li|make friends|meet (?:new |more )?people|night.?life|concert|festival|music|jazz|blues|theat|club|parties|galler|museum|(?<!job )market|exhibition|events|\bbars?\b|danc|indie",
    "nature": r"\bгор(?:ы|ам|ах|н\w*|ами)\b|природ|\bлес(?:а|у|ом|ной|ные|ных)?\b|троп[ыауе]|поход|хайкин|скал[ыа]|пустын|кактус|парк(?:и|а|ов|ам|е|ом|ах)?\b|водопад|озер|набереж|рек[аиу]\b|каяк|ущель|зелен[ыао]|побереж|океанск\w* (?:утес|скал)|mountain|nature|forest|woods|hiking|hikes?|trails?|\bparks?\b|waterfalls?|desert|cact|lake|river|kayak|cliffs?|outdoors|green spaces?|canyon",
}
PATTERNS["atmosphere"] += r"|домик|тих\w* улиц|европейск\w* (?:город|стил)|art.deco|high.rises?"
PATTERNS["social"] += r"|техно\b|кинотеатр|бейсбол|баскетбол|techno|basketball|baseball|operas?"
PATTERNS["nature"] += r"|тропин|сосн|морской воздух|pine trees|pine woods"
PATTERNS["social"] += r"|университет|студенческ|стартап|гастроном|кухн|ресторан|\bспорт|музе|оркестр|кампус|university|campus|startup|cuisine|restaurant|\bsport|symphony"
PATTERNS["nature"] += r"|лыж|велотур|национальн\w* парк|skiing"
BIKE_NETWORK = r"велодорож|велополос|велосет|велоинфра|веломаршрут|велосипедн\w* (?:инфра|дорож|полос|сет)|инфраструктур\w* для велосипед|bike (?:lanes?|paths?|network|infrastructure)|cycl(?:ing|e) (?:infrastructure|network|lanes?|paths?)|bike.friendly"
PARK_BIKE = r"вел\w*[^,.]{0,20}(?:до парка|в парк|к паркам)|(?:доступ\w* |до |в )парк\w*[^,.]{0,16}вел|(?:bike|cycling|biking)[^,.]{0,16}(?:to |access )parks?|parks? (?:by bike|by bicycle|on a bike)"
NEGATE = r"(?:не хочу|не нужен|не нужна|без |убери|исключи|не интерес|не люблю|не важ|безразлич|не учитыв|remove |drop |avoid |no |not into|without |don't want|don't like|not important)"
# A compact bilingual concept lexicon also provides an offline fallback without weights.
GROUPS = (
    "fairy.?tale|magic|storybook|сказоч|сказк|замок|chateau|castle",
    "cobbles?|брусчат|мощен",
    "brick|кирпич",
    "victorian|викториан",
    "historic|old town|старин|историч|старый город",
    "co[sz]y|уют|charm|storybook|сказк|fairy.?tale",
    "skyscrapers?|небоскреб|высотк|skyline",
    "art deco|ар.деко",
    "loft|лофт",
    "nightlife|night life|bars|club|вечерин|тусов|ночн|бар[ыа]|клуб",
    "jazz|джаз",
    "blues|блюз",
    "кантри|country music",
    "live music|жив\\w* музык|концерт|concert",
    "theat|театр|musical|мюзикл",
    "market|ярмарк|рынок",
    "gallery|galleries|галере|выставк|exhibition",
    "festival|фестивал",
    "друз|общени|людей|people|social|встреч|gathering|уличн|street|market|festival|фестивал",
    "mountain|горн|\\bгоры|\\bгорах",
    "лес|forest|wooded|woodland",
    "lake|озер",
    "river|рек[аи]|речн",
    "waterfall|водопад",
    "hiking|троп|поход|хайкин",
    "desert|пустын|кактус|cact",
    "canyon|каньон",
    "клифф|утес|cliff",
    "парк|park|зелен|green",
    "beach|пляж",
    "каяк|kayak",
    "gardens?|сады|садов",
)


def cycling_metric(text):
    if re.search(PARK_BIKE, text, re.I):
        return "park_bike"
    if re.search(BIKE_NETWORK, text, re.I):
        return "bike_network"
    return None


def source(card):
    return card.get("url") or "https://en.wikipedia.org/wiki/" + quote(
        card["place"].replace(" ", "_"), safe=",:"
    )


def extract(text, current=None):
    s = text.lower().replace("ё", "е")
    values = {}
    if re.search(r"сбрось образ жизни|clear lifestyle", s):
        return {k: None for k in TOPICS}
    for phrase in re.split(r"[,;.!?\n]|\s+(?:но|а|и|but|and)\s+", s):
        phrase = phrase.strip()
        for k, pattern in PATTERNS.items():
            if not re.search(pattern, phrase):
                continue
            if k == "nature" and (re.search("пляж|beach", phrase) or re.search(PARK_BIKE, phrase)):
                remainder = re.sub(
                    r"озер\w*|lake|парк\w*|parks?|river beach|ocean beach", "", phrase
                )
                if not re.search(pattern, remainder):
                    continue
            if re.search(NEGATE, phrase):
                values[k] = None
                continue
            if (
                k == "nature"
                and re.fullmatch(r"(?:только |only )?(?:озеро|lake)(?: only)?", phrase)
                and (current or {}).get("beach")
            ):
                continue
            if k == "social" and re.search(
                r"\d\s*(?:million |млн |тысяч )?(?:people|людей)", phrase
            ):
                continue
            query = phrase
            if k == "social" and re.fullmatch(
                r"(?:хочу |много |a lot of )?(?:людей|people|social life|общения|друзей)", phrase, re.I
            ):
                query = "встречи, уличные мероприятия, фестивали и общение / social events and festivals"
            values[k] = ((values.get(k) or "") + " " + query).strip()[:300]
    return values


def documents():
    return [
        "passage: " + CARDS[key][topic][lang]
        for key in CITIES
        for topic in TOPICS
        for lang in LANGS
    ]


def fingerprint():
    return hashlib.sha256(json.dumps([CITIES, documents()]).encode()).hexdigest()


@lru_cache(maxsize=1)
def runtime():
    import onnxruntime as rt
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json")).compile()
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    model = rt.InferenceSession(
        str(MODEL / "model.onnx"), sess_options=opt, providers=["CPUExecutionProvider"]
    )
    return tok, model


def encode(sentences):
    tok, model = runtime()
    chunks = []
    for start in range(0, len(sentences), 16):
        batch = [x.ids[:128] for x in tok.encode_batch(sentences[start : start + 16])]
        ids = np.ones((len(batch), max(map(len, batch))), dtype=np.int64)
        for i, row in enumerate(batch):
            ids[i, : len(row)] = row
        mask = (ids != 1).astype(np.int64)
        hidden = model.run(
            ["last_hidden_state"],
            dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids)),
        )[0]
        pooled = (hidden * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
        chunks.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-8))
    return np.concatenate(chunks).astype(np.float32)


@lru_cache(maxsize=1)
def index():
    if not all(p.is_file() for p in (MODEL / "tokenizer.json", MODEL / "model.onnx", INDEX)):
        return None
    with np.load(INDEX, allow_pickle=False) as data:
        if data["revision"].item() != fingerprint():
            return None
        return data["vectors"].reshape(len(CITIES), len(TOPICS), len(LANGS), 384)


def concepts(text):
    return {i for i, p in enumerate(GROUPS) if re.search(p, text.lower().replace("ё", "е"))}


@lru_cache(maxsize=1)
def card_concepts():
    return {
        (key, k): concepts(c["ru"] + " " + c["en"])
        for key, card in CARDS.items()
        for k, c in card.items()
    }


@lru_cache(maxsize=256)
def match(topic, query, method="hybrid"):
    wanted = concepts(query)
    lexical = np.array(
        [len(wanted & card_concepts()[key, topic]) / max(1, len(wanted)) for key in CITIES]
    )
    try:
        table = index()
        if table is None:
            return dict(zip(CITIES, lexical.tolist())), "lexicon" if lexical.any() else "missing"
        q = encode(["query: " + query])[0]
        sims = (table[:, TOPICS.index(topic)] @ q).mean(axis=1)
        # Relative similarity, never interpreted as a probability.
        norm = (sims - sims.min()) / max(float(np.ptp(sims)), 0.02)
        scores = 0.65 * norm + 0.35 * lexical if lexical.any() else norm
        if method != "cards":
            from retrieval import retrieve
            articles, _ = retrieve(topic, query)
            if method == "hybrid":
                # Preserve specific descriptions while allowing a strong article hit to surface.
                expanded = articles["articles_hybrid"]
                scores = .8 * np.maximum(scores, expanded) + .2 * np.minimum(scores, expanded)
            else:
                scores = articles[method]
        return dict(zip(CITIES, scores.tolist())), "E5"
    except (ImportError, OSError, RuntimeError, ValueError):
        return dict(zip(CITIES, lexical.tolist())), "lexicon" if lexical.any() else "missing"


def infer_topic(text):
    """Conservative routing for paraphrases with no lexical trigger."""
    if len(text) < 8 or re.search(NEGATE + r"|\d|[$€₽]", text, re.I):
        return None
    try:
        table = index()
        if table is None:
            return None
        scores = (table @ encode(["query: " + text])[0]).mean(axis=2)
    except (ImportError, OSError, RuntimeError, ValueError):
        return None
    best = scores.max(axis=0)
    if best.max() - scores.mean() >= 0.038 and np.diff(np.sort(best))[-1] >= 0.013:
        return TOPICS[int(best.argmax())]
    return None


if __name__ == "__main__":
    vectors = encode(documents())
    assert vectors.shape == (len(CITIES) * len(TOPICS) * len(LANGS), 384) and np.isfinite(vectors).all()
    np.savez_compressed(INDEX, revision=fingerprint(), vectors=vectors)
    print("Bilingual index", vectors.shape)
