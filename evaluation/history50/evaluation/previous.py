"""Предыдущий CityMatch для парного эксперимента. Используется только из CLI."""

import hashlib
import importlib
import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

from core import semantic
from core.catalog import DATA, ROOT

REVISION = "ac660e70e18fe0c14c64f2271d54f3b3ac67f537"
MODULES = ("contracts", "lifestyle", "domain", "local_intent", "agent")


BASELINE = ROOT / "evaluation/results/before-fixes.zip"
LOGS = ROOT / "evaluation/results/deepseek-logs.zip"
STABLE = ROOT / "evaluation/results/before-adaptive.zip"
STABLE_LOGS = ROOT / "evaluation/results/stability-logs.zip"


def check_inputs(model, tasks):
    """Проверяем состав и порядок исходной панели, а также неизменность оценщика."""
    with ZipFile(LOGS) as archive:
        plan = json.loads(archive.read("primary/plan.json"))
    if model != plan["model"] or list(map(list, tasks)) != plan["tasks"]:
        raise ValueError("Comparison requires the original model and 80 inputs in order")
    for name in ("cases.json", "check.json", "challenge.json", "dialogs.py"):
        path = "evaluation/" + name
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != plan["files"][path]:
            raise ValueError(f"Different evaluation file: {name}")


def before_fixes(db):
    return archived(db, BASELINE, LOGS, "primary")


def before_adaptive(db):
    return archived(db, STABLE, STABLE_LOGS, "run1")


@contextmanager
def archived(db, source, logs, run):
    """Загружаем исходники проверенной версии в отдельный пакет."""
    with ZipFile(logs) as archive:
        hashes = json.loads(archive.read(f"{run}/plan.json"))["files"]
    with TemporaryDirectory(prefix="citymatch-") as directory:
        root = Path(directory)
        package = root / "citymatch_before"
        package.mkdir()
        with ZipFile(source) as archive:
            for name in sorted(p for p in hashes if p.startswith("core/")):
                code = archive.read(name)
                if hashlib.sha256(code).hexdigest() != hashes[name]:
                    raise ValueError(f"Changed reference code: {name}")
                (package / Path(name).name).write_bytes(code)
        (root / "data").mkdir()
        for name in ("cities.csv", "bna.csv", "beaches.json", "lifestyle.json", "lifestyle_e5.npz"):
            (root / "data" / name).write_bytes((DATA / name).read_bytes())
        sys.path.insert(0, directory)
        try:
            from citymatch_before import agent, catalog, deepseek, semantic as old_semantic

            if catalog.load_catalog() != db:
                raise ValueError("Versions disagree on city data")
            old_semantic.MODEL = semantic.MODEL
            yield SimpleNamespace(
                Agent=agent.Agent,
                DeepSeek=deepseek.DeepSeek,
                ServiceError=deepseek.ServiceError,
                semantic=old_semantic,
            )
        finally:
            sys.path.remove(directory)
            for name in list(sys.modules):
                if name == "citymatch_before" or name.startswith("citymatch_before."):
                    sys.modules.pop(name)


def original(path):
    return subprocess.check_output(["git", "show", f"{REVISION}:{path}"], cwd=ROOT)


@contextmanager
def previous_version(db):
    """Извлекаем только пять исходников из Git. Рабочие файлы пользователя не переключаем."""
    if set(MODULES) & sys.modules.keys():
        raise RuntimeError("Run this benchmark in a fresh Python process")
    with TemporaryDirectory(prefix="citymatch-") as directory:
        root = Path(directory)
        for name in MODULES:
            (root / f"{name}.py").write_bytes(original(f"{name}.py"))
        (root / "data").mkdir()
        for filename in (
            "cities.csv",
            "bna.csv",
            "beaches.json",
            "lifestyle.json",
            "lifestyle_e5.npz",
        ):
            old = original("data/" + filename)
            now = (DATA / filename).read_bytes()
            if old != now and (filename.endswith(".npz") or old != now.replace(b"\r\n", b"\n")):
                raise ValueError(f"Different catalog: {filename}")
            (root / "data" / filename).write_bytes(old)
        sys.path.insert(0, directory)
        try:
            previous = importlib.import_module("agent")
            previous.lifestyle.MODEL = semantic.MODEL
            if sys.modules["domain"].load_catalog() != db:
                raise ValueError("Versions disagree on city data")
            yield previous
        finally:
            sys.path.remove(directory)
            for name in MODULES:
                sys.modules.pop(name, None)


def snapshot(session, db):
    """Сохраняем старое ранжирование. Предупреждения соответствуют Text.response старого UI."""
    result = session.snapshot(db)
    p = result["profile"]
    hidden = set(p["interests"])
    if any(w["feature"] in ("bike_network", "park_bike") for w in p["preferences"]):
        hidden.add("mobility")
    return dict(
        action=session.status,
        trace=session.trace,
        topic=session.pending if session.status == "ask" else None,
        question=None,
        priority=bool(session.question),
        focus=session.focus,
        ids=result["ordered_ids"],
        profile=p,
        saved=session.state,
        preview=session.preview is not None,
        unverified=sorted(set(session.unverified) - hidden),
        components=list(next(iter(result["rows"].values()))["contributions"]),
        violations=[list(v) for key in session.focus for v in result["rows"][key]["violations"]],
        alternatives=[a["patch"] for a in result["alternatives"]],
    )
