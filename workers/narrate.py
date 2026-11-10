"""Speak each segment with Kokoro and listen back with Whisper. Runs in its own environment.

usage: python -I workers/narrate.py <request.json>
"""

import json
import re
import sys
from pathlib import Path

import mlx_whisper
import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

WHISPER = "mlx-community/whisper-large-v3-turbo"
SEED = 7
RATE = 24000
GOOD_RECALL = 0.85
SLOWER_EACH_TRY = 0.05
BASE_SPEED = 0.92
WORD = re.compile(r"[a-z']+")


def words(text):
    return WORD.findall(text.lower())


def recall(script, heard):
    wanted = words(script)
    got = set(words(heard))
    return sum(w in got for w in wanted) / max(len(wanted), 1)


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    out = Path(request["out_dir"])
    voice = request["voice"]
    pipeline = KPipeline(lang_code=voice[0])
    report = {}
    for segment, text in request["texts"].items():
        best = None
        for attempt in range(request["regenerations"] + 1):
            speed = BASE_SPEED - SLOWER_EACH_TRY * attempt
            torch.manual_seed(SEED + attempt)
            audio = np.concatenate(
                [r.audio.numpy() for r in pipeline(text, voice=voice, speed=speed)]
            )
            path = out / f"{segment}.try{attempt}.wav"
            sf.write(path, audio, RATE)
            heard = mlx_whisper.transcribe(str(path), path_or_hf_repo=WHISPER)["text"]
            score = recall(text, heard)
            if best is None or score > best["recall"]:
                best = {
                    "recall": score,
                    "path": path,
                    "seconds": len(audio) / RATE,
                    "attempt": attempt,
                }
            if score >= GOOD_RECALL:
                break
        final = out / f"{segment}.wav"
        best["path"].replace(final)
        for leftover in out.glob(f"{segment}.try*.wav"):
            leftover.unlink()
        report[segment] = {
            "file": final.name,
            "seconds": best["seconds"],
            "recall": round(best["recall"], 3),
            "regenerated": best["attempt"],
        }
    (out / "report.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
