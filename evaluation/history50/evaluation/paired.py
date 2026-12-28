"""Парное испытание CityMatch. Требует явного лимита HTTP-запросов."""

import argparse
import hashlib
import json
import os
import tomllib
from contextlib import nullcontext
from pathlib import Path
from random import Random
from time import perf_counter

import httpx

from core import semantic
from core.agent import Agent
from core.catalog import ROOT, load_catalog
from core.deepseek import DeepSeek, MODEL, ServiceError
from . import adaptive, dialogs, previous

# Языки 16 исходных формулировок совпадают с архивным пилотом.
PILOT = (
    "L1:ru L2:ru L3:en L4:ru L5:en L6:ru L7:en L8:ru "
    "V7:en D2:ru S3:en D5:ru C5:ru E5:en E3:en S7:ru"
).split()


def cases():
    return {
        c["id"]: c
        for name in ("cases", "check", "challenge")
        for c in json.loads((dialogs.DIR / f"{name}.json").read_bytes())
    }


def panel():
    """Все 56 задач минимум раз. Для пилота и новых задач проверяем оба перевода."""
    tasks = [tuple(item.split(":")) for item in PILOT]
    fixed = {name for name, _ in tasks}
    rest = [k for k in cases() if k not in fixed and not k.startswith("X")]
    tasks += [(name, ("ru", "en")[i % 2]) for i, name in enumerate(rest)]
    tasks += [(k, lang) for k in cases() if k.startswith("X") for lang in ("ru", "en")]
    tasks += [(k, "en" if lang == "ru" else "ru") for k, lang in tasks[: len(PILOT)]]
    first = tasks.pop(0)
    Random(42).shuffle(tasks)
    return [first] + tasks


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


def run_one(old, db, case, lang, version, key, client, meter):
    seed = case.get("seed", {})
    if case["id"] == "L2":
        seed = json.loads((ROOT / "examples/acceptance.json").read_bytes())[0]["args"]["patch"]
    before = version == "previous"
    legacy = before and hasattr(old, "Session")
    agent_cls = old.Agent if before and not legacy else Agent
    adapter_cls = old.DeepSeek if before else DeepSeek
    service_error = old.ServiceError if before and not legacy else ServiceError
    session = old.Session(state=seed) if legacy else agent_cls(db, seed)
    meter.log = []
    steps = []
    api_error = ""
    elapsed = 0
    for turn, message in enumerate(case[lang].split("|"), 1):
        meter.tag = case["id"], lang, version, turn
        adapter = adapter_cls(key)
        adapter.client = adapter.client.with_options(http_client=client, max_retries=0)
        start = perf_counter()
        try:
            if legacy:
                session.turn(db, message, adapter, lang)
                api_error = session.error
                state = previous.snapshot(session, db)
            else:
                session.turn(message, adapter, lang)
                state = dialogs.snapshot(session)
                if "seed" in case or hasattr(session, "study"):
                    state.update(adaptive.evidence(session))
            steps.append(state)
        except service_error as exc:
            api_error = str(exc)
        elapsed += perf_counter() - start
        if api_error:
            break

    if meter.refused:
        api_error = "limit"
    if api_error:
        failure = api_error
    elif "seed" in case:
        failure = adaptive.grade(db, steps[-1], case)
    elif case["expected"].get("first_ask") and steps[0]["topic"] != case["expected"]["first_ask"]:
        failure = "first_clarification"
    else:
        failure = dialogs.assess(db, steps[-1], case["expected"])
    return dict(
        case=case["id"],
        lang=lang,
        version=version,
        ok=int(not failure),
        failure=failure,
        calls=len(meter.log),
        tokens=sum(r.get("tokens", 0) for r in meter.log),
        ms=round(elapsed * 1000),
        steps=steps,
        requests=meter.log,
    )


def experiment(
    key,
    output,
    limit,
    tasks,
    *,
    resume=False,
    before_fixes=False,
    current_only=False,
    adaptive_test=False,
):
    data = cases()
    if adaptive_test:
        data.update(adaptive.tasks())
    db = load_catalog()
    output.mkdir(parents=True, exist_ok=resume)
    frozen_files = sorted((ROOT / "core").glob("*.py")) + [
        dialogs.DIR / name
        for name in (
            "cases.json",
            "check.json",
            "challenge.json",
            "dialogs.py",
            "paired.py",
            "previous.py",
        )
    ]
    frozen_files += [ROOT / "examples/acceptance.json", *sorted((ROOT / "data").glob("*.*"))]
    if before_fixes:
        frozen_files += [previous.BASELINE, previous.LOGS]
    if adaptive_test:
        frozen_files += [
            previous.STABLE,
            previous.STABLE_LOGS,
            adaptive.SUITE,
            dialogs.DIR / "adaptive.py",
        ]
    fingerprints = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in frozen_files
    }
    reference = previous.BASELINE.name if before_fixes else previous.REVISION
    if adaptive_test:
        reference = previous.STABLE.name
    if current_only:
        reference = None
    plan = dict(previous=reference, model=MODEL, limit=limit, tasks=tasks, files=fingerprints)
    manifest = output / "plan.json"
    frozen = json.dumps(plan, indent=2)
    if resume and manifest.read_text(encoding="utf-8") != frozen:
        raise SystemExit("Resume requires the original plan and limit")
    manifest.write_text(frozen, encoding="utf-8")
    target = output / "results.jsonl"
    done = set()
    if resume and target.exists():
        for line in target.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["pair"], row["version"]))
    meter = Meter(output / "requests.txt", limit)
    hooks = {"request": [meter.before], "response": [meter.after]}
    source = previous.before_fixes if before_fixes else previous.previous_version
    if adaptive_test:
        source = previous.before_adaptive
    with nullcontext() if current_only else source(db) as old, httpx.Client(
        follow_redirects=False, event_hooks=hooks
    ) as client, target.open("a", encoding="utf-8") as out:
        # Инициализируем оба индекса вне замера времени и до первого платного запроса.
        semantic.match("nature", "river")
        if old and (before_fixes or adaptive_test):
            old.semantic.match("nature", "river")
        elif old and old.lifestyle.match("nature", "river")[1] != "E5":
            raise RuntimeError("The previous system requires the same E5 model")
        first = {"ru": True, "en": False}
        consecutive_errors = 0
        for pair, (ident, lang) in enumerate(tasks, 1):
            order = ("previous", "current") if first[lang] else ("current", "previous")
            if current_only:
                order = ("current",)
            first[lang] = not first[lang]
            for version in order:
                if (pair, version) in done:
                    continue
                if meter.used >= limit:
                    return
                row = run_one(old, db, data[ident], lang, version, key, client, meter)
                row["pair"] = pair
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(pair, ident, lang, version, row["failure"] or "ok", meter.used, flush=True)
                transport_error = row["failure"] in ("api", "network")
                consecutive_errors = consecutive_errors + 1 if transport_error else 0
                refused = any(400 <= req.get("http", 0) < 500 for req in meter.log)
                if (
                    refused
                    or row["failure"] in ("key", "rate", "limit")
                    or (transport_error and (meter.used == 1 or consecutive_errors >= 2))
                ):
                    return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid-limit", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Compare against the 71/80 and 77/80 release, plus 28 new dialogs",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--current-only", action="store_true", help="Run the working agent only")
    mode.add_argument(
        "--before-fixes",
        action="store_true",
        help="Run both the archived 56/80 agent and the working version live",
    )
    parser.add_argument("--only", nargs="+", help="Subset, e.g. L1:ru C4:en")
    args = parser.parse_args()
    tasks = [tuple(k.split(":")) for k in args.only] if args.only else panel()
    data = cases()
    if args.adaptive:
        if args.before_fixes:
            parser.error("Choose one reference version")
        previous.check_inputs(MODEL, panel())
        data.update(adaptive.tasks())
        if not args.only:
            tasks.extend((key, lang) for key in adaptive.tasks() for lang in ("ru", "en"))
    if any(name not in data or lang not in ("ru", "en") for name, lang in tasks):
        parser.error("Use case:language")
    if args.before_fixes and not args.only:
        previous.check_inputs(MODEL, tasks)
    key = configured_key()
    if not key or args.paid_limit < 1:
        parser.error("Set the key and a positive --paid-limit")
    experiment(
        key,
        args.output,
        args.paid_limit,
        tasks,
        resume=args.resume,
        before_fixes=args.before_fixes,
        current_only=args.current_only,
        adaptive_test=args.adaptive,
    )


if __name__ == "__main__":
    main()
