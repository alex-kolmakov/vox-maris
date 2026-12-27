"""Which sounds may be named, the checks on a spoken script, and the rules that attribute sounds."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from scipy import ndimage

from voxmaris.sections import Section
from voxmaris.sources import Detector, registry

LOW_SOUND_HZ = 250.0
MAX_OVER_BUDGET = 1.6

BANNED_TECHNICAL = {
    "hertz", "kilohertz", "hz", "khz", "utc", "percent", "decibel", "decibels", "db",
    "spectrogram", "embedding", "threshold", "algorithm", "logit",
}  # fmt: skip
BANNED_STORY = {"imagine", "mystery", "mysterious", "mysteries", "journey", "secret", "secrets"}
BANNED_SOURCES = {
    "whale", "whales", "dolphin", "dolphins", "fish", "shrimp", "seal", "seals", "crab", "crabs",
    "grouper", "groupers", "orca", "orcas", "animal", "animals", "boat", "boats", "ship", "ships",
    "vessel", "vessels", "engine", "engines", "propeller", "rain", "earthquake", "volcano", "ice",
    "reef", "coral", "creature", "creatures", "species",
}  # fmt: skip
BANNED_HYPE = {
    "shocking", "terrifying", "unbelievable", "incredible", "insane", "mindblowing", "strangest",
    "weirdest", "creepy", "secret", "secrets", "haunting", "eerie",
}  # fmt: skip
MAX_UNCERTAINTY_MENTIONS = 2
MAX_OPENER_REPEATS = 2
BANNED_BAIT = (
    "everything changes", "changes everything", "will surprise", "surprise you", "will make you",
    "won't believe", "you will not believe",
    "lean in", "stay until", "wait until", "the answer comes",
)  # fmt: skip
# Someone at the recording site may well know; the tool only knows what it could not name.
BANNED_CLAIMS = (
    "no person", "no human", "nobody knows", "no one knows", "nobody has", "no one has",
    "has ever", "never been",
)  # fmt: skip
BANNED_FILLER = (
    "underwater microphone", "most typical", "typical stretch", "one of the clearest",
    "most distinct", "you will hear", "you'll hear", "here is its", "stands out because",
    "this section begins", "this section falls",
)  # fmt: skip
BANNED_OUTSIDE_OUTRO = (
    "not known", "unknown", "no one knows", "nobody has", "no one has", "unidentified",
    "not identified", "has not been identified",
)  # fmt: skip
SPED_UP = "sped up"
REPEAT_WORDS = 4
REPEAT_SEGMENTS = 3
REG = registry().detectors
RULES = registry().selection
BIOLOGICAL_ID = "biological_call"
BIOLOGICAL = REG[BIOLOGICAL_ID].spoken
SHRIMP_ID, HUMPBACK_ID, VESSEL_ID = "snapping_shrimp", "humpback", "vessel"
SHRIMP, HUMPBACK, VESSEL = REG[SHRIMP_ID].spoken, REG[HUMPBACK_ID].spoken, REG[VESSEL_ID].spoken
HEDGED_WORDS = {w for d in REG.values() if d.claim == "possibly" for w in d.words} - {
    "whale",
    "whales",
}
HEDGES = ("possibly", "perhaps", "might", "may ", "could")
COLUMN_S = 10.0
_DIGIT = re.compile(r"\d")
_WORD = re.compile(r"[a-zA-Z']+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def span_words(seconds: float) -> str:
    """A length of time as a rough phrase; the video never says exact numbers."""
    minutes = seconds / 60
    bands = (
        (3, "a couple of minutes"), (20, "several minutes"), (40, "about half an hour"),
        (75, "about an hour"), (100, "around an hour and a half"), (150, "about two hours"),
        (210, "about three hours"), (270, "about four hours"), (330, "about five hours"),
    )  # fmt: skip
    return next((word for limit, word in bands if minutes < limit), "several hours")


_ORDINAL = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]


def when_words(start_s: float, total_s: float) -> str:
    """Where in the recording a time falls, in words."""
    if total_s >= 3600:
        hour = int(start_s // 3600)
        return f"in the {_ORDINAL[hour]} hour" if hour < len(_ORDINAL) else "much later on"
    share = start_s / max(total_s, 1.0)
    return (
        "at the start" if share < 0.25 else "around the middle" if share < 0.6 else "near the end"
    )


def _centre(row: dict[str, Any]) -> float:
    return float(np.sqrt(max(row["f_lo"], 5.0) * row["f_hi"]))


def _box(row: dict[str, Any]) -> dict[str, float]:
    return {k: float(row[k]) for k in ("t0", "t1", "f_lo", "f_hi")}


def show_grade(row: dict[str, Any]) -> str | None:
    """Worth showing "alone", only in a "group" of similar sounds, or not at all (None)."""
    contour = row.get("contour")
    if (
        not contour
        or row.get("scale") != RULES.contour_scale
        or contour.get("tonal_frames", 0.0) < RULES.show_min_tonal_frames
    ):
        return None
    return "alone" if row["t1"] - row["t0"] >= RULES.show_alone_min_s else "group"


def contour_kind(row: dict[str, Any]) -> str | None:
    """ "call" for one sound worth showing that moves in pitch; None otherwise.

    No trill or whistle: on hand-marked sounds the pitch tracker hops between harmonics, so a
    count of rises and falls mostly measured the tracker, not the call."""
    contour = row.get("contour")
    if (
        not contour
        or show_grade(row) is None
        or contour.get("level_jump_db", 0.0) > RULES.contour_max_level_jump_db
        or contour.get("gap_s", 0.0) >= RULES.contour_max_gap_s
    ):
        return None
    return "call" if contour["range_octaves"] >= RULES.call_min_range_octaves else None


def find_vessel_passages(found: list[dict[str, Any]]) -> list[tuple[float, float, float]]:
    """Low sound rising well above its own floor for minutes."""
    detector = REG[VESSEL_ID]
    assert detector.band_hz and detector.floor_seconds and detector.rise_db and detector.min_seconds  # noqa: S101
    rows = [
        (chunk["start_s"] + COLUMN_S * i, row, chunk["soundscape"]["edges"])
        for chunk in found
        for i, row in enumerate(chunk["soundscape"]["db"])
    ]
    window = int(detector.floor_seconds / COLUMN_S)
    if len(rows) < window:
        return []
    times = np.array([r[0] for r in rows])
    edges = np.asarray(rows[0][2], float)
    centres = np.sqrt(edges[:-1] * edges[1:])
    low_hz, high_hz = detector.band_hz
    band = np.array([r[1] for r in rows], float)[:, (centres >= low_hz) & (centres < high_hz)]
    low = 10 * np.log10(np.mean(10 ** (band / 10), axis=1))
    excess = ndimage.median_filter(
        low - ndimage.percentile_filter(low, 20, size=window, mode="nearest"), 7, mode="nearest"
    )
    joined = ndimage.binary_closing(excess >= detector.rise_db, structure=np.ones(13, dtype=bool))
    labels, _ = ndimage.label(joined)
    passages: list[tuple[float, float, float]] = []
    for slices in ndimage.find_objects(labels):
        if slices is None:
            continue
        a, b = slices[0].start, slices[0].stop
        if (b - a) * COLUMN_S >= detector.min_seconds:
            loudest = float(times[a + int(np.argmax(low[a:b]))])
            passages.append((float(times[a]), float(times[b - 1]) + COLUMN_S, loudest))
    return passages


def _matches_shape(row: dict[str, Any], detector: Detector) -> bool:
    if detector.band_hz is None or detector.duration_s is None:
        return False
    length = row["t1"] - row["t0"]
    low, high = detector.band_hz
    shortest, longest = detector.duration_s
    return low <= _centre(row) <= high and shortest <= length <= longest


def confirm_runs(
    runs: dict[str, list[tuple[float, float]]], every: list[dict[str, Any]]
) -> dict[str, list[tuple[float, float]]]:
    """Some detectors also need a detected sound of the right pitch and length in the run."""
    confirmed: dict[str, list[tuple[float, float]]] = {}
    for key, items in runs.items():
        detector = REG[key]
        kept = items
        if detector.needs_matching_sound:
            kept = [
                (a, b)
                for a, b in items
                if any(_matches_shape(r, detector) and r["t0"] < b and r["t1"] > a for r in every)
            ]
        if kept:
            confirmed[key] = kept
    return confirmed


def attribute(
    sections: list[Section],
    found: list[dict[str, Any]],
    runs: dict[str, list[tuple[float, float]]],
    passages: list[tuple[float, float, float]] | None = None,
) -> list[list[str]]:
    """Names we can stand behind, per section, from the frozen rules in the registry."""
    shrimp = REG[SHRIMP_ID]
    names: list[list[str]] = []
    for section in sections:
        inside = [
            c["crackle"]
            for c in found
            if c.get("crackle") and section.start_s <= c["start_s"] < section.end_s
        ]
        here: list[str] = []
        if inside and (
            float(np.median([c["rate"] for c in inside])) >= (shrimp.crackle_rate or 0.0)
            and float(np.median([c["kurtosis"] for c in inside]))
            >= (shrimp.crackle_kurtosis or 0.0)
        ):
            here.append(SHRIMP)
        here += [
            REG[key].spoken
            for key, items in runs.items()
            if any(a < section.end_s and b > section.start_s for a, b in items)
        ]
        if any(a < section.end_s and b > section.start_s for a, b, _ in passages or []):
            here.append(VESSEL)
        if any(
            section.start_s <= row["t0"] < section.end_s and row.get("clear") and contour_kind(row)
            for chunk in found
            for row in chunk.get("sounds", [])
        ):
            here.append(BIOLOGICAL)
        names.append(here)
    return names


def list_claims(
    sections: list[Section], names: list[list[str]], total_s: float
) -> list[dict[str, Any]]:
    """Every claim the detectors made, for the agent to weigh."""
    words = {d.spoken: d for d in REG.values()}
    return [
        {
            "id": f"s{section.number}:{name}",
            "section": section.number,
            "source": name,
            "wording": words[name].claim,
            "when": when_words(section.start_s, total_s),
            "evidence": words[name].how_we_know,
            "other_claims_here": [other for other in here if other != name],
        }
        for section, here in zip(sections, names, strict=True)
        for name in here
    ]


def apply_decision(names: list[list[str]], drop: list[str]) -> list[list[str]]:
    """Remove the claims the deliberation dropped, keyed `s<part>:<name>`."""
    gone = set(drop)
    return [
        [name for name in here if f"s{number}:{name}" not in gone]
        for number, here in enumerate(names, start=1)
    ]


def _wording_issues(sid: str, text: str, words: list[str], allowed: frozenset[str]) -> list[str]:
    issues: list[str] = []
    lowered = text.lower()
    if _DIGIT.search(text):
        issues.append(f"{sid}: contains digits; use plain words or omit them")
    for label, banned in (
        ("technical term", BANNED_TECHNICAL),
        ("story device", BANNED_STORY),
        ("unsupported sound source", BANNED_SOURCES - allowed),
    ):
        found = sorted(banned.intersection(words))
        if found:
            issues.append(f"{sid}: {label} not allowed: {', '.join(found)}")
    issues += [f"{sid}: filler, remove: {p}" for p in BANNED_FILLER if p in lowered]
    issues += [f"{sid}: do not promise or bait: {p}" for p in BANNED_BAIT if p in lowered]
    issues += [
        f"{sid}: you cannot know what other people know; say what this tool could not name: {p}"
        for p in BANNED_CLAIMS
        if p in lowered
    ]
    hype = sorted(BANNED_HYPE.intersection(words))
    if hype:
        issues.append(f"{sid}: hype, remove: {', '.join(hype)}")
    return issues


def _hedge_issues(sid: str, words: list[str], text: str) -> list[str]:
    named = HEDGED_WORDS.intersection(words)
    if not {"whale", "whales"}.intersection(words):
        named -= {"blue"}  # blue water is not a blue whale
    if not named:
        return []
    lowered = f"{text.lower()} "
    return (
        []
        if any(h in lowered for h in HEDGES)
        else [f"{sid}: say possibly when naming this source"]
    )


def _phrase_issues(
    sid: str, words: list[str], phrases: dict[tuple[str, ...], set[str]]
) -> list[str]:
    issues: list[str] = []
    for start in range(len(words) - REPEAT_WORDS + 1):
        key = tuple(words[start : start + REPEAT_WORDS])
        seen_in = phrases.setdefault(key, set())
        before = len(seen_in)
        seen_in.add(sid)
        if len(seen_in) == REPEAT_SEGMENTS and before < REPEAT_SEGMENTS:
            issues.append(f"{sid}: this wording is overused, say it differently: {' '.join(key)}")
    return issues


def _sentence_issues(sid: str, text: str, sentences: dict[str, str]) -> list[str]:
    issues: list[str] = []
    for sentence in _SENTENCE.split(text.strip()):
        key = sentence.strip().lower()
        if len(key.split()) >= 5:
            if key in sentences and sentences[key] != sid:
                issues.append(f"{sid}: repeats a sentence already used in {sentences[key]}")
            sentences.setdefault(key, sid)
    return issues


SOUND_WORDS = frozenset((
    "trill", "whistle", "pulse", "click", "moan", "boom", "knock", "grunt", "chirp", "snap",
    "crackle", "rumble", "hum", "song", "sweep", "croak", "buzz", "thump", "rattle",
))  # fmt: skip
CALLBACK_PHRASES = (
    "from the start", "the opening sound", "from the beginning", "heard first", "at the start",
    "we started", "back to the first",
)  # fmt: skip
_WORD_MIN_SHARED = 5
_TOTAL_COUNT = re.compile(r"\b(?:dozens|hundreds|thousands|millions) of sounds\b")


def _grounding_issues(sid: str, text: str, plan: dict[str, Any]) -> list[str]:
    """Teaser scripts only: describe a sound only with words from its own act's facts."""
    segments = {seg["id"]: seg for seg in plan["segments"]}
    segment = segments[sid]
    act = segment.get("act")
    related = [s for s in plan["segments"] if s is segment or (act and s.get("act") == act)]
    evidence = " ".join(str({k: v for k, v in s.items() if k != "clip"}) for s in related).lower()
    lowered = text.lower()
    words = {w.lower().rstrip("s") for w in _WORD.findall(text)}
    issues = [
        f"{sid}: '{w}' is not in the facts for this part; describe it only with the facts"
        for w in sorted(words & SOUND_WORDS)
        if w not in evidence
    ]
    callback_allowed = segment["kind"] == "close" or segment.get("facts", {}).get(
        "this_is_the_opening_sound"
    )
    if not callback_allowed and any(p in lowered for p in CALLBACK_PHRASES):
        issues.append(
            f"{sid}: this is not the opening sound; do not call it the sound from the start"
        )
    teasers = segment.get("facts", {}).get("you_may_mention_one_or_two", "")
    if segment["kind"] == "map" and teasers:
        wanted = {w for w in _WORD.findall(teasers.lower()) if len(w) >= _WORD_MIN_SHARED}
        if wanted and not wanted & {w.lower() for w in _WORD.findall(text)}:
            issues.append(f"{sid}: describe one or two of the coming parts: {teasers}")
    return issues


_HOOK_HEDGE = re.compile(r"\b(possibly|perhaps|probably|maybe|may|might|could)\b", re.IGNORECASE)
_HOOK_END = re.compile(r"\bsound(s)? like this[.!]?$", re.IGNORECASE)
_SOME_A = re.compile(r"\b(some|others|many|most) (are|were) (\w+ )?an?\b", re.IGNORECASE)
_NAME = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]+")


def _cold_open_issues(script: dict[str, str]) -> list[str]:
    """A plural followed by "a", and a place named in both the hook and the line after it."""
    issues = [
        f"{sid}: '{m.group(0)}' mixes a plural with 'a'; use a plural or 'the pulse of a ...'"
        for sid, text in script.items()
        for m in _SOME_A.finditer(text)
    ]
    hook, where = script.get("h_hook", ""), script.get("m_where", "")
    hedge = _HOOK_HEDGE.search(hook)
    if hedge:
        issues.append(
            f"h_hook: say it plainly, without '{hedge.group(0)}': ... can sound like this."
        )
    if hook.strip() and not _HOOK_END.search(hook.strip()):
        issues.append("h_hook: end on 'can sound like this.' and add nothing after it")
    again = sorted(set(_NAME.findall(hook.strip())) & set(_NAME.findall(where.strip())))
    if again:
        issues.append(f"m_where: already said in the opening line, leave out: {', '.join(again)}")
    return issues


def script_issues(
    script: dict[str, str], plan: dict[str, Any], allowed_words: frozenset[str] = frozenset()
) -> list[str]:
    """Checks that need no model. Empty means the script may be used."""
    budgets = {seg["id"]: seg["words"] for seg in plan["segments"] if seg["words"]}
    issues = [f"{sid}: missing" for sid in budgets if not script.get(sid, "").strip()]
    issues += [f"{sid}: not a segment in the plan" for sid in script if sid not in budgets]
    sentences: dict[str, str] = {}
    phrases: dict[tuple[str, ...], set[str]] = {}
    sped_up_seen = False
    total_said = 0
    uncertainty = 0
    openers: dict[str, int] = {}
    for sid, text in script.items():
        if sid not in budgets:
            continue
        words = [w.lower() for w in _WORD.findall(text)]
        issues += _wording_issues(sid, text, words, allowed_words)
        issues += _hedge_issues(sid, words, text)
        issues += _phrase_issues(sid, words, phrases)
        issues += _sentence_issues(sid, text, sentences)
        if "hook" in plan:
            issues += _grounding_issues(sid, text, plan)
        uncertainty += any(p in text.lower() for p in BANNED_OUTSIDE_OUTRO)
        if uncertainty > MAX_UNCERTAINTY_MENTIONS:
            issues.append(f"{sid}: too many mentions that sounds are unidentified; say it less")
        opener = " ".join(words[:2])
        openers[opener] = openers.get(opener, 0) + 1
        if len(words) > 3 and openers[opener] > MAX_OPENER_REPEATS:
            issues.append(f"{sid}: starts the same way as other lines: {opener}")
        total_said += len(_TOTAL_COUNT.findall(text.lower()))
        if total_said > 1 and _TOTAL_COUNT.search(text.lower()):
            issues.append(f"{sid}: the total number of sounds is already said; say it only once")
        if SPED_UP in text.lower():
            if sped_up_seen:
                issues.append(f"{sid}: say only once in the whole script that sounds are sped up")
            sped_up_seen = True
        if len(words) > budgets[sid] * MAX_OVER_BUDGET:
            issues.append(f"{sid}: {len(words)} words, budget is about {budgets[sid]}; shorten it")
    return issues + _cold_open_issues({k: v for k, v in script.items() if k in budgets})
