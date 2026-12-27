"""Narrate many lines in one run with Kokoro, and hear each one back with Whisper. Runs on a CUDA
GPU (a Nebius Serverless AI Job), beside narrate.py, whose way of speaking it shares.

usage: python batch.py <requests.json> <out_dir>
requests.json: [{"name", "text", "voice", "speed", "regenerations"}, ...]
Writes <out_dir>/<name>.wav for each request, and <out_dir>/report.json with each line's length,
the share of its words Whisper heard, and the time it took. A line heard badly is spoken again,
a little slower, and the best try is kept. A line already in <out_dir> is not spoken again.
"""

import json
import shutil
import sys
import tempfile
import time
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel, KPipeline
from narrate import GOOD_RECALL, Kokoro, recall, speak
from torch.nn.functional import interpolate
from transformers import pipeline

KOKORO = "hexgrad/Kokoro-82M"
KOKORO_REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"  # pragma: allowlist secret
WHISPER = "openai/whisper-large-v3-turbo"
WHISPER_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"  # pragma: allowlist secret
WHISPER_RATE = 16000


@contextmanager
def staged(out: Path) -> Iterator[Path]:
    """Write to local disk first, then copy once: a mounted bucket takes no seeks or renames."""
    with tempfile.NamedTemporaryFile(suffix=out.suffix) as tmp:
        yield Path(tmp.name)
        shutil.copyfile(tmp.name, out)


def write_json(path: Path, data: dict) -> None:
    with staged(path) as local:
        local.write_text(json.dumps(data, indent=1))


def write_wav(path: Path, audio: np.ndarray, rate: int) -> None:
    with staged(path) as local, wave.open(str(local), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def pinned(name: str) -> str:
    return hf_hub_download(KOKORO, name, revision=KOKORO_REVISION)


def engines(requests: list[dict]) -> dict:
    """One Kokoro per voice and speed, all on the same pinned weights."""
    model = KModel(KOKORO, config=pinned("config.json"), model=pinned("kokoro-v1_0.pth"))
    model = model.to("cuda").eval()
    speakers = {}
    for voice, speed in {(r["voice"], r["speed"]) for r in requests}:
        talk = KPipeline(lang_code=voice[0], repo_id=KOKORO, model=model)
        speakers[voice, speed] = Kokoro(voice, speed, talk, pinned(f"voices/{voice}.pt"))
    return speakers


def main() -> None:
    requests = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {"lines": {}}
    started = time.time()
    speakers = engines(requests)
    listener = pipeline(
        "automatic-speech-recognition", model=WHISPER, revision=WHISPER_REVISION,
        dtype=torch.float16, device="cuda",
    )  # fmt: skip

    def hear(audio: np.ndarray, rate: int) -> str:
        wide = torch.from_numpy(audio.astype(np.float32))[None, None]
        size = int(len(audio) * WHISPER_RATE / rate)
        mono = interpolate(wide, size=size, mode="linear", align_corners=False)[0, 0].numpy()
        given = {"raw": mono, "sampling_rate": WHISPER_RATE}
        return listener(given, generate_kwargs={"language": "en"})["text"]

    report.update(
        model=KOKORO,
        revision=KOKORO_REVISION,
        listener=WHISPER,
        listener_revision=WHISPER_REVISION,
        gpu=torch.cuda.get_device_name(0),
        load_s=round(time.time() - started, 1),
    )
    for request in requests:
        target = out / f"{request['name']}.wav"
        if target.is_file() and request["name"] in report["lines"]:
            print(f"{request['name']}: already spoken", flush=True)
            continue
        began = time.time()
        engine = speakers[request["voice"], request["speed"]]
        best = None
        for attempt in range(request["regenerations"] + 1):
            audio = speak(engine, request["text"], attempt)
            heard = hear(audio, engine.rate)
            score = recall(request["text"], heard)
            if best is None or score > best[0]:
                best = (score, audio, heard, attempt)
            if score >= GOOD_RECALL:
                break
        score, audio, heard, attempt = best
        write_wav(target, audio, engine.rate)
        report["lines"][request["name"]] = {
            "seconds": round(len(audio) / engine.rate, 3),
            "recall": round(score, 3),
            "heard": heard.strip(),
            "regenerated": attempt,
            "generate_s": round(time.time() - began, 2),
        }
        write_json(report_path, report)
        print(f"{request['name']}: {report['lines'][request['name']]}", flush=True)
    report["total_s"] = round(time.time() - started, 1)
    write_json(report_path, report)


if __name__ == "__main__":
    main()
