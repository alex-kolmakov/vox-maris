"""Speak each segment and listen back with Whisper. Runs in its own environment.

Ming voices (US_Emma, UK_George, ...) need "ming_dir" in the request: the folder holding the
Ming-3.0-tts code and the Ming-3.0-tts-0.5b weights. Kokoro voices look like "bf_emma".

Each sentence is spoken on its own and joined with a pause, then the whole line is slowed a
little without changing its pitch: one-shot speech runs sentences together too fast to follow.

usage: python -I workers/narrate.py <request.json>
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import mlx_whisper
import numpy as np
import soundfile as sf
import torch

WHISPER = "mlx-community/whisper-large-v3-turbo"
SEED = 7
GOOD_RECALL = 0.85
WORD = re.compile(r"[a-z']+")
SENTENCE = re.compile(r"(?<=[.?!])\s+")
KOKORO_VOICE = re.compile(r"^[a-z]{2}_[a-z]+$")
KOKORO_RATE = 24000
KOKORO_SPEED = 0.92
KOKORO_SLOWER_EACH_TRY = 0.05
MING_TEMPO = 0.86  # Ming's English voices ignore its speed control and speak at about 200 a minute
PAUSE_S = {".": 0.55, "!": 0.55, "?": 0.75}
EDGE_DB = -45.0  # quieter than this at either end of a sentence is trimmed before the pause


def words(text):
    return WORD.findall(text.lower())


def recall(script, heard):
    wanted = words(script)
    got = set(words(heard))
    return sum(w in got for w in wanted) / max(len(wanted), 1)


def sentences(text):
    return [s.strip() for s in SENTENCE.split(text.strip()) if s.strip()]


def trim(audio, rate):
    """Cut silence the voice model left at either end, keeping a few milliseconds of tail."""
    window = max(1, int(rate * 0.01))
    frames = len(audio) // window
    if frames == 0:
        return audio
    level = 20 * np.log10(
        np.sqrt((audio[: frames * window].reshape(frames, window) ** 2).mean(1)) + 1e-9
    )
    loud = np.flatnonzero(level > level.max() + EDGE_DB)
    if loud.size == 0:
        return audio
    start = max(0, loud[0] - 2) * window
    end = min(frames, loud[-1] + 4) * window
    return audio[start:end]


def slow_down(audio, rate, tempo, scratch):
    """Pitch-preserving slow-down with ffmpeg's atempo; 1.0 leaves the audio as it is."""
    if tempo == 1.0:
        return audio
    source, target = scratch.with_suffix(".in.wav"), scratch.with_suffix(".out.wav")
    sf.write(source, audio, rate)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-af",
            f"atempo={tempo}",
            str(target),
        ],
        check=True,
    )
    slowed, _ = sf.read(target, dtype="float32")
    source.unlink()
    target.unlink()
    return slowed


class Kokoro:
    def __init__(self, voice):
        from kokoro import KPipeline  # noqa: PLC0415  (only the Kokoro environment has it)

        self.voice = voice
        self.rate = KOKORO_RATE
        self.tempo = 1.0
        self.pipeline = KPipeline(lang_code=voice[0])

    def say(self, sentence, attempt):
        speed = KOKORO_SPEED - KOKORO_SLOWER_EACH_TRY * attempt
        parts = self.pipeline(sentence, voice=self.voice, speed=speed)
        return np.concatenate([r.audio.numpy() for r in parts])


class Ming:
    def __init__(self, voice, ming_dir):
        sys.path.insert(0, str(Path(ming_dir) / "Ming-3.0-tts"))
        from ming_tts import MingTTS  # noqa: PLC0415  (only the Ming environment has it)

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.voice = voice
        self.model = MingTTS(
            str(Path(ming_dir) / "Ming-3.0-tts-0.5b"), device=device, text_normalization=False
        )
        self.rate = self.model.sample_rate
        self.tempo = MING_TEMPO

    def say(self, sentence, attempt):
        wave = self.model.synthesize(
            task="IP", text=sentence, controls={"ip": self.voice}, use_zero_spk_emb=True
        )
        return wave.float().cpu().numpy().squeeze()


def speak(engine, text, attempt, scratch):
    pieces = []
    for index, sentence in enumerate(sentences(text)):
        torch.manual_seed(SEED + 101 * attempt + index)
        pieces.append(trim(engine.say(sentence, attempt), engine.rate))
        pieces.append(np.zeros(int(PAUSE_S.get(sentence[-1], 0.4) * engine.rate), dtype=np.float32))
    audio = np.concatenate(pieces[:-1]) if pieces else np.zeros(0, dtype=np.float32)
    return slow_down(audio, engine.rate, engine.tempo, scratch)


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    out = Path(request["out_dir"])
    voice = request["voice"]
    engine = Kokoro(voice) if KOKORO_VOICE.match(voice) else Ming(voice, request["ming_dir"])
    report = {}
    for segment, text in request["texts"].items():
        best = None
        for attempt in range(request["regenerations"] + 1):
            audio = speak(engine, text, attempt, out / f"{segment}.scratch")
            path = out / f"{segment}.try{attempt}.wav"
            sf.write(path, audio, engine.rate)
            heard = mlx_whisper.transcribe(str(path), path_or_hf_repo=WHISPER)["text"]
            score = recall(text, heard)
            if best is None or score > best["recall"]:
                best = {
                    "recall": score,
                    "path": path,
                    "seconds": len(audio) / engine.rate,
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
