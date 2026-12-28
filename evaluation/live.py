"""Живой замер на отмеченных в panel.txt диалогах. Все HTTP-попытки расходуют лимит."""

import argparse
import hashlib
import json
import os
import tomllib
from pathlib import Path
from time import perf_counter

import httpx

from core import semantic
from core.agent import Agent
from core.catalog import ROOT, load_catalog
from core.deepseek import DeepSeek, MODEL, ServiceError
from . import adaptive, dialogs

DIR = Path(__file__).parent


def cases():
    return {
        c["id"]: c
        for name in ("cases", "check", "challenge", "adaptive")
        for c in json.loads((DIR / f"{name}.json").read_bytes())
    }


def panel():
    return [task.split(":") for task in (DIR / "panel.txt").read_text().split()]


def configured_key():
    path = ROOT / ".streamlit/secrets.toml"
    if path.is_file():
        try:
            return str(
                tomllib.loads(path.read_text(encoding="utf-8-sig"))["DEEPSEEK_API_KEY"]
            ).strip()
        except (tomllib.TOMLDecodeError, KeyError, UnicodeError):
            raise SystemExit("Check DEEPSEEK_API_KEY in secrets.toml") from None
    return os.getenv("DEEPSEEK_API_KEY", "").strip()


class Meter:
    """Считаем перед отправкой. В журнале нет ключа, заголовков и текста HTTP-запроса."""

    def __init__(self, path, limit):
        self.path = path
        self.limit = limit
        self.used = len(path.read_bytes().splitlines()) if path.exists() else 0
        self.refused = False
        self.log = []

    def before(self, request):
        if (
            request.method != "POST"
            or str(request.url) != "https://api.deepseek.com/chat/completions"
        ):
            raise ValueError("Unexpected destination")
        if self.used >= self.limit:
            self.refused = True
            raise TimeoutError("Request budget reached")
        self.used += 1
        with self.path.open("a", encoding="utf-8") as out:
            print(self.used, *self.tag, file=out)
        self.log.append(dict(number=self.used, turn=self.tag[-1]))

    def after(self, response):
        call = self.log[-1]
        call["http"] = response.status_code
        if not response.is_success:
            return
        response.read()
        try:
            data = response.json()
            call["model"] = data.get("model")
            call["tokens"] = (data.get("usage") or {}).get("total_tokens", 0)
            msg = data["choices"][0]["message"]
            call["tools"] = [t["function"] for t in (msg.get("tool_calls") or [])]
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            call["invalid_response"] = True


def grade(db, case, steps):
    if "seed" in case:
        return adaptive.grade(db, steps[-1], case)
    expected = case["expected"]
    if expected.get("first_ask") and steps[0]["topic"] != expected["first_ask"]:
        return "first_clarification"
    return dialogs.assess(db, steps[-1], expected)


def run_one(db, case, lang, key, client, meter):
    seed = case.get("seed", {})
    if case["id"] == "L2":
        seed = json.loads((ROOT / "examples/acceptance.json").read_bytes())[0]["args"]["patch"]
    agent = Agent(db, seed)
    meter.log = []
    steps, times = [], []
    failure = ""
    for turn, message in enumerate(case[lang].split("|"), 1):
        meter.tag = case["id"], lang, "current", turn
        model = DeepSeek(key, http_client=client)
        start = perf_counter()
        try:
            agent.turn(message, model, lang)
            steps.append({**dialogs.snapshot(agent), **adaptive.evidence(agent)})
        except ServiceError as exc:
            failure = "limit" if meter.refused else str(exc)
        times.append(round(1000 * (perf_counter() - start)))
        if failure:
            break

    failure = failure or grade(db, case, steps)
    return dict(
        case=case["id"],
        lang=lang,
        version="current",
        ok=int(not failure),
        failure=failure,
        calls=len(meter.log),
        tokens=sum(r.get("tokens", 0) for r in meter.log),
        ms=sum(times),
        turn_ms=times,
        steps=steps,
        requests=meter.log,
    )


def experiment(key, output, limit, tasks, *, resume=False):
    data, db = cases(), load_catalog()
    if any(k not in data or lang not in ("ru", "en") for k, lang in tasks):
        raise ValueError("Unknown task")
    semantic.match("nature", "river")
    output.mkdir(parents=True, exist_ok=resume)
    files = [
        *sorted((ROOT / "core").glob("*.py")),
        *sorted((ROOT / "data").glob("*.*")),
        ROOT / "examples/acceptance.json",
        DIR / "panel.txt",
        DIR / "live.py",
        DIR / "adaptive.py",
        DIR / "dialogs.py",
        *sorted(DIR.glob("*.json")),
    ]
    hashes = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }
    plan = json.dumps(dict(model=MODEL, limit=limit, tasks=tasks, files=hashes), indent=2)
    manifest = output / "plan.json"
    if resume and manifest.read_text(encoding="utf-8") != plan:
        raise SystemExit("Inputs or limit changed since the first invocation")
    manifest.write_text(plan, encoding="utf-8")
    target = output / "results.jsonl"
    done = len(target.read_bytes().splitlines()) if resume and target.exists() else 0
    meter = Meter(output / "requests.txt", limit)
    hooks = {"request": [meter.before], "response": [meter.after]}
    errors = 0
    with httpx.Client(
        event_hooks=hooks, limits=httpx.Limits(keepalive_expiry=120)
    ) as client, target.open("a", encoding="utf-8") as out:
        for i, (ident, lang) in enumerate(tasks[done:], done + 1):
            if meter.used >= limit:
                break
            row = run_one(db, data[ident], lang, key, client, meter)
            row["pair"] = i
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(i, ident, lang, row["failure"] or "ok", meter.used, flush=True)
            errors = errors + 1 if row["failure"] == "api" else 0
            if row["failure"] in ("key", "rate", "limit") or errors >= 2:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid-limit", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", nargs="+", help="Example: L1:ru X3:en")
    args = parser.parse_args()
    key = configured_key()
    if not key or args.paid_limit < 1:
        parser.error("Provide a key and a positive limit")
    tasks = [k.split(":") for k in args.only] if args.only else panel()
    experiment(key, args.output, args.paid_limit, tasks, resume=args.resume)


if __name__ == "__main__":
    main()
