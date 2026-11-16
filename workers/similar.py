"""Count how many other sounds are really alike each candidate, using SurfPerch. Own environment.

usage: python -I workers/similar.py <request.json>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import tensorflow as tf
from scipy import signal

DATA = Path(
    os.environ.get("VOXMARIS_DATA") or Path(__file__).resolve().parents[2] / "vox-maris-data"
)
MODEL = str(DATA / "models/kagglehub/google/surfperch/tensorFlow2/1/1")
MODEL_RATE = 32000
WINDOW_S = 5
BATCH = 64


def isolate(handle, rate, box):
    low = min(max(box["f_lo"] / 1.3, 15.0), 0.4 * rate)
    high = min(max(box["f_hi"] * 1.3, low * 1.5), 0.48 * rate)
    start = max(0.0, box["t0"] - 0.05)
    handle.seek(int(start * rate))
    x = handle.read(int((box["t1"] - start + 0.05) * rate), dtype="float64", always_2d=True)[:, 0]
    x = np.nan_to_num(x)[: WINDOW_S * rate]
    if len(x) < 32:
        return np.zeros(WINDOW_S * MODEL_RATE, np.float32)
    band = signal.butter(4, [low, high], "bandpass", fs=rate, output="sos")
    x = signal.sosfiltfilt(band, x - x.mean())
    ramp = min(int(0.02 * rate), len(x) // 2)
    if ramp:
        x[:ramp] *= np.linspace(0, 1, ramp)
        x[-ramp:] *= np.linspace(1, 0, ramp)
    y = signal.resample_poly(x, MODEL_RATE, rate)[: WINDOW_S * MODEL_RATE]
    out = np.zeros(WINDOW_S * MODEL_RATE)
    begin = (len(out) - len(y)) // 2
    out[begin : begin + len(y)] = y
    return (out / (np.abs(out).max() + 1e-9) * 0.9).astype(np.float32)


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    model = tf.saved_model.load(MODEL).signatures["serving_default"]
    boxes = request["boxes"]
    waves = []
    with sf.SoundFile(request["path"]) as handle:
        for box in boxes:
            waves.append(isolate(handle, handle.samplerate, box))
    embedded = [
        model(inputs=tf.constant(np.stack(waves[i : i + BATCH])))["embedding"].numpy()
        for i in range(0, len(waves), BATCH)
    ]
    vectors = np.concatenate(embedded).astype(np.float64)
    vectors = (vectors - vectors.mean(0)) / (vectors.std(0) + 1e-9)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    counts = []
    for group in request["groups"]:
        others = group["others"]
        if not others:
            counts.append(0)
            continue
        similarity = vectors[others] @ vectors[group["anchor"]]
        counts.append(int(np.sum(similarity >= request["bar"])))
    Path(request["out"]).write_text(json.dumps(counts))


if __name__ == "__main__":
    main()
