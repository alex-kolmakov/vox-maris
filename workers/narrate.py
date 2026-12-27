"""Speak each segment and listen back with Whisper. Runs in its own environment.

Kokoro voices look like "bf_emma" (the default). Ming voices (US_Emma, UK_George, ...) are
optional and need "ming_dir" in the request: the folder holding the Ming-3.0-tts code and the
Ming-3.0-tts-0.5b weights.

Each sentence is spoken on its own and joined with a pause: one-shot speech runs sentences
together too fast to follow. Each Ming call picks its own version of the voice, so a sentence
whose pitch strays from the voice's reference pitch is spoken again with another seed.

usage: python -I workers/narrate.py <request.json>
"""

import json
import re
import sys
from math import gcd
from pathlib import Path

import numpy as np
import torch

WHISPER = "mlx-community/whisper-large-v3-turbo"  # on Apple silicon, through mlx-whisper
WHISPER_ELSEWHERE = "large-v3-turbo"  # the same model through faster-whisper, on CPU (Linux)
WHISPER_RATE = 16000


class Listener:
    """Whisper, to hear each narrated segment back: mlx-whisper on a Mac, faster-whisper elsewhere."""

    def __init__(self):
        try:
            import mlx_whisper  # noqa: PLC0415  (only Apple silicon has it)

            self.engine = "mlx-whisper"
            self.hear = lambda path: mlx_whisper.transcribe(path, path_or_hf_repo=WHISPER)["text"]
        except ImportError:
            from faster_whisper import WhisperModel  # noqa: PLC0415

            model = WhisperModel(WHISPER_ELSEWHERE, device="cpu", compute_type="int8")
            self.engine = "faster-whisper"
            # the samples themselves, at Whisper's rate: faster-whisper's own file reading goes
            # through PyAV, whose options change between versions
            self.hear = lambda path: " ".join(
                s.text for s in model.transcribe(whisper_samples(path), language="en")[0]
            )


def whisper_samples(path):
    """A narrated segment as Whisper takes it: mono float32 samples at 16 kHz."""
    import soundfile as sf  # noqa: PLC0415  (the Nebius image, which imports this file, has neither)
    from scipy.signal import resample_poly  # noqa: PLC0415

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    step = gcd(WHISPER_RATE, rate)
    return resample_poly(mono, WHISPER_RATE // step, rate // step).astype(np.float32)


SEED = 7
GOOD_RECALL = 0.85
WORD = re.compile(r"[a-z']+")
SENTENCE = re.compile(r"(?<=[.?!])\s+")
KOKORO_VOICE = re.compile(r"^[a-z]{2}_[a-z]+$")
KOKORO_RATE = 24000
KOKORO_SPEED = 0.92
KOKORO_SLOWER_EACH_TRY = 0.05
PAUSE_S = {".": 0.4, "!": 0.4, "?": 0.55}
REFERENCE = "Here is the whole recording as one picture, from the first minute to the last."
PITCH_TOLERANCE = 0.08  # a sentence this far from the reference pitch sounds like another voice
PITCH_TRIES = 4
EDGE_DB = -45.0  # quieter than this at either end of a sentence is trimmed before the pause


def words(text):
    return WORD.findall(text.lower())


ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
NUMBER = re.compile(r"\d[\d,]*")


def spoken(n):
    """A whole number in words, as the script has it: Whisper writes "900" for "nine hundred"."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    for unit, name in (
        (10**9, "billion"),
        (10**6, "million"),
        (1000, "thousand"),
        (100, "hundred"),
    ):
        if n >= unit:
            rest = n % unit
            return f"{spoken(n // unit)} {name}" + (f" {spoken(rest)}" if rest else "")
    return str(n)


def recall(script, heard):
    wanted = words(script)
    heard = NUMBER.sub(lambda m: f" {spoken(int(m.group(0).replace(',', '')))} ", heard)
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


def median_pitch(audio, rate):
    """Median voice pitch by autocorrelation over voiced frames; None if too little voice."""
    frame, hop = int(0.04 * rate), int(0.01 * rate)
    shortest, longest = int(rate / 400), int(rate / 80)
    found = []
    for start in range(0, len(audio) - frame, hop):
        piece = audio[start : start + frame] * np.hanning(frame)
        if np.sqrt((piece**2).mean()) < 0.01:
            continue
        ac = np.correlate(piece, piece, "full")[frame - 1 :]
        lag = shortest + int(np.argmax(ac[shortest:longest]))
        if ac[lag] > 0.5 * ac[0]:
            found.append(rate / lag)
    return float(np.median(found)) if len(found) >= 10 else None


class Kokoro:
    def __init__(self, voice, speed=KOKORO_SPEED, pipeline=None, voice_file=None):
        from kokoro import KPipeline  # noqa: PLC0415  (only the Kokoro environment has it)

        self.voice = voice_file or voice
        self.speed = speed
        self.rate = KOKORO_RATE
        self.target = None  # one consistent voice already
        self.pipeline = pipeline or KPipeline(lang_code=voice[0])

    def say(self, sentence, attempt):
        speed = self.speed - KOKORO_SLOWER_EACH_TRY * attempt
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
        torch.manual_seed(SEED)
        self.target = median_pitch(self.say(REFERENCE, 0), self.rate)

    def say(self, sentence, attempt):
        wave = self.model.synthesize(
            task="IP", text=sentence, controls={"ip": self.voice}, use_zero_spk_emb=True
        )
        return wave.float().cpu().numpy().squeeze()


def steady(engine, sentence, attempt, index):
    """Speak a sentence; with Ming, retry until its pitch matches the reference voice."""
    best, best_miss = None, None
    for retry in range(PITCH_TRIES if engine.target else 1):
        torch.manual_seed(SEED + 101 * attempt + 1009 * retry + index)
        audio = trim(engine.say(sentence, attempt), engine.rate)
        if not engine.target:
            return audio
        pitch = median_pitch(audio, engine.rate)
        miss = abs(pitch / engine.target - 1) if pitch else 1.0
        if best is None or miss < best_miss:
            best, best_miss = audio, miss
        if miss <= PITCH_TOLERANCE:
            break
    return best


def speak(engine, text, attempt):
    pieces = []
    for index, sentence in enumerate(sentences(text)):
        pieces.append(steady(engine, sentence, attempt, index))
        pieces.append(np.zeros(int(PAUSE_S.get(sentence[-1], 0.4) * engine.rate), dtype=np.float32))
    return np.concatenate(pieces[:-1]) if pieces else np.zeros(0, dtype=np.float32)


def main():
    import soundfile as sf  # noqa: PLC0415

    request = json.loads(Path(sys.argv[1]).read_text())
    out = Path(request["out_dir"])
    voice = request["voice"]
    speed = request.get("speed") or KOKORO_SPEED
    engine = Kokoro(voice, speed) if KOKORO_VOICE.match(voice) else Ming(voice, request["ming_dir"])
    listener = Listener()
    (out / "listener.json").write_text(json.dumps({"engine": listener.engine}))
    report = {}
    for segment, text in request["texts"].items():
        best = None
        for attempt in range(request["regenerations"] + 1):
            audio = speak(engine, text, attempt)
            path = out / f"{segment}.try{attempt}.wav"
            sf.write(path, audio, engine.rate)
            heard = listener.hear(str(path))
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
