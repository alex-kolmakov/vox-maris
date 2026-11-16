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
CHUNK_S = 600
HUMPBACK_RATE = 10000
MULTI_RATE = 24000
MULTI_WINDOW = 120000
HUMPBACK_MIN_SOURCE_RATE = 10000


def blocks(path):
    with sf.SoundFile(path) as handle:
        rate = handle.samplerate
        while True:
            block = handle.read(rate * CHUNK_S, dtype="float64", always_2d=True)[:, 0]
            if len(block) < rate * 5:
                return
            block = np.nan_to_num(block)
            yield block - block.mean(), rate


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
    for block, rate in blocks(request["path"]):
        if use_humpback:
            x = resampled(block, rate, HUMPBACK_RATE)
            out = humpback.signatures["score"](
                waveform=tf.constant(x[None, :, None]),
                context_step_samples=tf.constant(HUMPBACK_RATE, tf.int64),
            )
            scores["humpback"] += [round(float(v), 3) for v in out["scores"].numpy()[0, :, 0]]
        y = resampled(block, rate, MULTI_RATE)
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
