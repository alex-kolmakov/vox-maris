"""Score a recording with Google's whale models. Runs in its own environment.

usage: python -I workers/whales.py <request.json>
"""

import json
import os
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import tensorflow as tf
from scipy import signal

DATA = Path(
    os.environ.get("VOXMARIS_DATA") or Path(__file__).resolve().parents[2] / "vox-maris-data"
)
ROOT = str(DATA / "models/kagglehub/google") + "/"
HUMPBACK = ROOT + "humpback-whale/tensorFlow2/humpback-whale/1"
MULTISPECIES = ROOT + "multispecies-whale/tensorFlow2/default/2"
# Short blocks: a 10-minute one needed more memory than a small machine has. A whole number of the
# multispecies model's 5-second windows.
CHUNK_S = 120
OVERLAP_S = 4  # extra audio for the humpback model's last windows (3.9 s long) of each block
HUMPBACK_STEP_S = 0.99  # the model steps in whole 30 ms frames: 33 of them, not exactly a second
HUMPBACK_RATE = 10000
MULTI_RATE = 24000
MULTI_WINDOW = 120000
HUMPBACK_MIN_SOURCE_RATE = 10000


def blocks(path):
    """Each block with OVERLAP_S more audio after it, the rate, and the seconds it is meant to cover."""
    with sf.SoundFile(path) as handle:
        rate, start = handle.samplerate, 0
        while True:
            handle.seek(start)
            block = handle.read(rate * (CHUNK_S + OVERLAP_S), dtype="float64", always_2d=True)[:, 0]
            if len(block) < rate * 5:
                return
            block = np.nan_to_num(block)
            yield block - block.mean(), rate, min(CHUNK_S, len(block) // rate)
            start += rate * CHUNK_S
            if start >= handle.frames:
                return


def per_second(scores, seconds):
    """One score for each second, at the model's true step, so times do not drift along a recording.
    A second the model could not score (the end of the recording) gets 0."""
    picked = []
    for second in range(seconds):
        index = round(second / HUMPBACK_STEP_S)
        picked.append(round(float(scores[index]), 3) if index < len(scores) else 0.0)
    return picked


def resampled(block, rate, target):
    divisor = gcd(rate, target)
    return signal.resample_poly(block, target // divisor, rate // divisor).astype(np.float32)


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    humpback = tf.saved_model.load(HUMPBACK)
    multi = tf.saved_model.load(MULTISPECIES)
    names = [c.decode() for c in multi.signatures["metadata"]()["class_names"].numpy()]
    wanted = {"multispecies:Bm": names.index("Bm"), "multispecies:Bp": names.index("Bp")}
    scores = {"humpback": [], **{key: [] for key in wanted}}
    use_humpback = sf.info(request["path"]).samplerate >= HUMPBACK_MIN_SOURCE_RATE
    for block, rate, seconds in blocks(request["path"]):
        if use_humpback:
            x = resampled(block, rate, HUMPBACK_RATE)
            out = humpback.signatures["score"](
                waveform=tf.constant(x[None, :, None]),
                context_step_samples=tf.constant(HUMPBACK_RATE, tf.int64),
            )
            scores["humpback"] += per_second(out["scores"].numpy()[0, :, 0], seconds)
        y = resampled(block[: rate * seconds], rate, MULTI_RATE)
        y = y[: len(y) // MULTI_WINDOW * MULTI_WINDOW]
        if len(y):
            out = multi.signatures["score"](
                waveform=tf.constant(y[None, :, None]),
                context_step_samples=tf.constant(MULTI_WINDOW, tf.int64),
            )
            values = out["score"].numpy()[0]
            for key, index in wanted.items():
                scores[key] += [round(float(v), 3) for v in values[:, index]]
    if not use_humpback:
        del scores["humpback"]
    Path(request["out"]).write_text(json.dumps(scores))


if __name__ == "__main__":
    main()
