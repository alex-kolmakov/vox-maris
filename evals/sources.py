"""Score every source detector and write its evidence card. Exit 1 if a detector misses its bar.

usage: uv run python evals/sources.py     (needs the recordings in evals/corpus.yaml, and make setup-media)
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

from voxmaris import detection
from voxmaris.paths import in_data
from voxmaris.provenance import file_sha
from voxmaris.sources import model_runs, registry
from voxmaris.storyboard import REG, SHRIMP_ID, VESSEL_ID, confirm_runs, find_vessel_passages

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / "workers/.venv/bin/python"
WORKER = ROOT / "workers/whales.py"
OUT = ROOT / "evals/evidence/sources.json"
CHUNK_S = 600
MIN_VESSEL_PRECISION = 0.5
MIN_VESSEL_EVENTS = 5
TUNED_ON = "fk01_reef"


def expand(value: str) -> Path:
    return in_data(value)


def paths(corpus: dict[str, Any]) -> dict[str, Path]:
    longest: dict[str, tuple[float, str]] = {}
    manifest = expand(corpus["manifest"])
    with manifest.open(newline="") as handle:
        for row in csv.DictReader(handle):
            duration = float(row["duration_s"] or 0)
            if row["id"] not in longest or duration > longest[row["id"]][0]:
                longest[row["id"]] = (duration, manifest.parent / row["local_path"])
    found = {name: Path(path) for name, (_, path) in longest.items()}
    found.update({name: expand(path) for name, path in corpus["extra"].items()})
    return found


def chunks(path: Path) -> list[tuple[float, Any, int]]:
    out = []
    with sf.SoundFile(path) as handle:
        rate = handle.samplerate
        offset = 0.0
        while True:
            block = handle.read(rate * CHUNK_S, dtype="float64", always_2d=True)[:, 0]
            if len(block) < rate * 20:
                return out
            clean = np.nan_to_num(block)
            analysis = min(rate, detection.ANALYSIS_MAX_RATE)
            out.append((offset, clean - clean.mean(), rate if analysis == rate else analysis))
            offset += len(block) / rate
            if analysis != rate:
                from scipy import signal  # noqa: PLC0415

                out[-1] = (out[-1][0], signal.resample_poly(out[-1][1], analysis, rate), analysis)


def crackle(path: Path) -> dict[str, Any]:
    stats = [detection.crackle_stats(x, rate) for _, x, rate in chunks(path)]
    usable = [s for s in stats if s]
    if not usable:
        return {"claimed": False, "rate": None, "kurtosis": None}
    rate = float(np.median([s["rate"] for s in usable]))
    kurtosis = float(np.median([s["kurtosis"] for s in usable]))
    d = REG[SHRIMP_ID]
    return {
        "claimed": rate >= (d.crackle_rate or 0) and kurtosis >= (d.crackle_kurtosis or 0),
        "rate": round(rate, 1),
        "kurtosis": round(kurtosis, 1),
    }


def whales(path: Path) -> dict[str, bool]:
    info = sf.info(path)
    with tempfile.TemporaryDirectory() as raw:
        scores = Path(raw) / "scores.json"
        request = Path(raw) / "request.json"
        request.write_text(json.dumps({"path": str(path), "out": str(scores)}))
        subprocess.run(
            [str(PYTHON), "-I", str(WORKER), str(request)], check=True, capture_output=True
        )
        runs = model_runs(json.loads(scores.read_text()), info.duration)
    sounds: list[dict[str, Any]] = []
    if any(REG[key].needs_matching_sound and items for key, items in runs.items()):
        for offset, x, rate in chunks(path):
            scale = next(s for s in detection.scales_for(int(rate)) if s.name == "LF")
            sounds += [
                {"t0": p.t0 + offset, "t1": p.t1 + offset, "f_lo": p.f_lo, "f_hi": p.f_hi}
                for p in detection.find_patches(x, rate, scale)[0]
            ]
    confirmed = confirm_runs(runs, sounds)
    return {key: key in confirmed for key, d in REG.items() if d.model}


def vessel(path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    found = [
        {"start_s": offset, "soundscape": detection.soundscape(x, rate)}
        for offset, x, rate in chunks(path)
    ]
    passages = find_vessel_passages(found)
    if "meta" in spec:
        start_text = json.loads(expand(spec["meta"]).read_text())["start"]
    else:
        start_text = spec["start"]
    start = dt.datetime.fromisoformat(start_text.replace("Z", "+00:00")).astimezone(dt.UTC)
    logged = []
    with expand(spec["log"]).open(newline="") as handle:
        for row in list(csv.reader(handle))[1:]:
            if row and row[0].strip():
                a = dt.datetime.fromisoformat(row[0].replace("Z", "+00:00")).astimezone(dt.UTC)
                b = dt.datetime.fromisoformat(row[1].replace("Z", "+00:00")).astimezone(dt.UTC)
                logged.append(((a - start).total_seconds(), (b - start).total_seconds()))
    hits = sum(any(a < e and b > s for s, e in logged) for a, b, _ in passages)
    return {"claims": len(passages), "true": hits, "log_rows_in_deployment": len(logged)}


def job(item: tuple[str, str, Any, Path]) -> tuple[str, str, Any]:
    kind, name, spec, path = item
    if kind == "crackle":
        return kind, name, crackle(path)
    if kind == "whales":
        return kind, name, whales(path)
    return kind, name, vessel(path, spec)


def card(
    claimed: dict[str, bool], plan: dict[str, list[str]], extra: dict[str, Any]
) -> dict[str, Any]:
    return {
        "present_found": sorted(n for n in plan["present"] if claimed.get(n)),
        "present_missed": sorted(n for n in plan["present"] if n in claimed and not claimed[n]),
        "absent_tested": sorted(n for n in plan["absent"] if n in claimed),
        "false_claims": sorted(n for n in plan["absent"] if claimed.get(n)),
        "claims_where_unknown": sorted(
            n for n, value in claimed.items() if value and n not in plan["present"] + plan["absent"]
        ),
        **extra,
    }


def main() -> int:
    corpus = yaml.safe_load((ROOT / "evals/corpus.yaml").read_text())
    where = paths(corpus)
    names = {n for key in REG if key in corpus for group in corpus[key].values() for n in group}
    jobs = [("crackle", n, None, where[n]) for n in sorted(names) if n in where]
    jobs += [
        ("whales", n, None, where[n])
        for n in sorted(names | set(where))
        if n in where and where[n].suffix.lower() in {".wav", ".flac", ".aif", ".aiff"}
    ]
    jobs += [("vessel", n, spec, where[n]) for n, spec in corpus["vessel_logs"].items()]
    results: dict[str, dict[str, Any]] = defaultdict(dict)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for kind, name, value in pool.map(job, jobs):
            results[kind][name] = value
            print(kind, name, value, flush=True)
    cards: dict[str, Any] = {}
    shrimp = {n: bool(r["claimed"]) for n, r in results["crackle"].items()}
    cards[SHRIMP_ID] = card(shrimp, corpus[SHRIMP_ID], {"measures": results["crackle"]})
    for key, detector in REG.items():
        if detector.model:
            cards[key] = card({n: r[key] for n, r in results["whales"].items()}, corpus[key], {})
    logs = results["vessel"]
    claims, true = sum(r["claims"] for r in logs.values()), sum(r["true"] for r in logs.values())
    fresh = {n: r for n, r in logs.items() if n != TUNED_ON}
    fresh_claims, fresh_true = (
        sum(r["claims"] for r in fresh.values()),
        sum(r["true"] for r in fresh.values()),
    )
    cards[VESSEL_ID] = {
        "sites": logs,
        "claims": claims,
        "true": true,
        "precision": round(true / max(claims, 1), 2),
        "rule_was_tuned_on": TUNED_ON,
        "new_site_claims": fresh_claims,
        "new_site_true": fresh_true,
        "new_site_precision": round(fresh_true / max(fresh_claims, 1), 2),
    }
    failures = []
    for key, value in cards.items():
        if key == VESSEL_ID:
            if claims < MIN_VESSEL_EVENTS or true / max(claims, 1) < MIN_VESSEL_PRECISION:
                failures.append(key)
        elif value["false_claims"] or not value["present_found"]:
            failures.append(key)
    document = {
        "registry_sha256": file_sha(ROOT / "src/voxmaris/sources.yaml"),
        "registry_version": registry().version,
        "cards": cards,
        "failed": failures,
    }
    OUT.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print("FAILED:" if failures else "ALL PASSED", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
