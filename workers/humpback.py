"""Score a recording with Google's humpback model, one value per second. Own environment.

usage: python -I workers/humpback.py <request.json>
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

MODEL = os.path.expanduser(
    "~/.cache/kagglehub/models/google/humpback-whale/tensorFlow2/humpback-whale/1"
)
RATE = 10000
CHUNK_S = 600


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    model = tf.saved_model.load(MODEL)
    scores = []
    with sf.SoundFile(request["path"]) as handle:
        rate = handle.samplerate
        divisor = gcd(rate, RATE)
        while True:
            block = handle.read(rate * CHUNK_S, dtype="float64", always_2d=True)[:, 0]
            if len(block) < rate * 4:
                break
            block = np.nan_to_num(block)
            block -= block.mean()
            x = signal.resample_poly(block, RATE // divisor, rate // divisor).astype(np.float32)
            out = model.signatures["score"](
                waveform=tf.constant(x[None, :, None]),
                context_step_samples=tf.constant(RATE, tf.int64),
            )
            scores += [round(float(v), 3) for v in out["scores"].numpy()[0, :, 0]]
    Path(request["out"]).write_text(json.dumps(scores))


if __name__ == "__main__":
    main()
