"""Plant known bugs in a throwaway copy and confirm the fast tests catch each one. Exit 1 if not."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "src/voxmaris/"
BUGS = [
    ("ledger ignored on resume", "runner.py", "recorded = self._store.ledger_get(key)", "recorded = None"),
    ("orphaned money forgotten", "budget.py", "for orphan in list(self._open.values()):", "for orphan in []:"),
    ("held money not counted", "budget.py", "self._spent[resource] + held + amount", "self._spent[resource] + amount"),
    ("torn tail not repaired", "store.py", 'if data and not data.endswith(b"\\n"):', "if False:"),
    ("SIGKILL treated as permanent", "runner.py", "if exit_code == -signal.SIGKILL:", "if False:"),
    ("argument values leak to the caller", "runner.py", "include_input=False", "include_input=True"),
    ("symlink followed", "workflow.py", "info = path.lstat()", "info = path.stat()"),
    ("silence accepted", "tools/inspect_recording.py", "if peak == 0.0:", "if peak < 0.0:"),
    ("attempt cap removed", "runner.py", "if attempt >= self._limits.tool_max_attempts:", "if attempt >= 10**6:"),
    ("deadline ignored", "runner.py", "if self._monotonic() >= self._deadline:", "if False:"),
    ("fixable error escapes the run", "workflow.py", "except ToolError as exc:", "except ZeroDivisionError as exc:"),
    ("stubborn item stops the run", "workflow.py", "            dead += 1", "            raise"),
    ("node spans may carry cost", "trace.py", "if self.kind not in LEAF_KINDS and any(", "if False and any("),
    ("noise floor ignored", "detection.py", "if patch.peak_db >= getattr(floors, scale.name):", "if True:"),
    ("percussive floor ignored", "detection.py", 'if row["peak_db"] >= floors.percussive[row["band"]]', "if True"),
    ("frequencies not clamped for Raven", "report.py", "high = min(nyquist, float(row[\"f_hi\"]))", "high = float(row[\"f_hi\"])"),
    ("agent turn cap removed", "agent/guard.py", "if self.turns > self._limits.agent_turns:", "if False:"),
    ("repeated answers not stopped", "agent/guard.py", "if signature == self._previous:", "if False:"),
    ("triage decision paid for twice", "agent/triage.py", "recorded = store.ledger_get(key)", "recorded = None"),
    ("script checks skipped", "storyboard.py", "if _DIGIT.search(text):", "if False:"),
    ("unsupported sources allowed in script", "storyboard.py", "BANNED_SOURCES - allowed", "frozenset()"),
    ("script paid for twice", "agent/writer.py", "recorded = writing.store.ledger_get(key)", "recorded = None"),
    ("writer failure not caught", "agent/writer.py", "except (AgentStoppedError, BudgetRefusedError) as exc:", "except ZeroDivisionError as exc:"),
    ("filler allowed in script", "storyboard.py", 'issues += [f"{sid}: filler, remove: {p}" for p in BANNED_FILLER if p in lowered]', "pass"),
    ("uncertainty allowed everywhere", "storyboard.py", "if uncertainty > MAX_UNCERTAINTY_MENTIONS:", "if False:"),
    ("hook gives the answer away", "story.py", "**{k: v for k, v in hook.facts.items() if k in HOOK_FACTS},", "**hook.facts,"),
    ("pulsing bursts called trills", "storyboard.py", 'or contour.get("level_jump_db", 0.0) > RULES.contour_max_level_jump_db', "or False"),
    ("sound words not grounded", "storyboard.py", "        if w not in evidence\n", "        if False\n"),
    ("filler phrases allowed to repeat", "storyboard.py", "REPEAT_SEGMENTS = 3", "REPEAT_SEGMENTS = 9"),
    ("examples have nothing to say", "story.py", "                        **_between(find.examples),\n", ""),
    ("opening clip replayed in its own part", "story.py", "            *([] if opening else silent),\n", "            *silent,\n"),
    ("examples replay the clip just heard", "story.py", "        others = find.examples[1:]\n", "        others = find.examples\n"),
    ("small changes get a part", "story.py", "    if abs(delta) >= MIN_CHANGE_DB:", "    if True:"),
    ("claims about what nobody knows allowed", "storyboard.py", "        for p in BANNED_CLAIMS\n", "        for p in ()\n"),
    ("one sound shown as two finds", "story.py", "if contour_kind(r) and not any(a <= r[\"t0\"] and r[\"t1\"] <= b for a, b in named)", "if contour_kind(r)"),
    ("loudest call picked over the longest", "story.py", "    calls.sort(key=_call_first, reverse=True)", "    calls.sort(key=lambda r: r[\"peak_db\"], reverse=True)"),
    ("bait allowed in the script", "storyboard.py", 'issues += [f"{sid}: do not promise or bait: {p}" for p in BANNED_BAIT if p in lowered]', "pass"),
    ("long stills not flagged", "tools/render_video.py", "if longest > MAX_STILL_S:", "if False:"),
    ("single confident seconds count as song", "sources.py", "if (index - start) * step_s >= min_run_s:", "if True:"),
    ("weak crackle named as shrimp", "storyboard.py", ">= (shrimp.crackle_rate or 0.0)", ">= 0.0"),
    ("named close-ups left out of the plan", "storyboard.py", "chosen = [*biological, *known, *rest][:MAX_CLOSEUPS]", "chosen = [*biological, *rest][:MAX_CLOSEUPS]"),
    ("shape check skipped for whales", "storyboard.py", "if detector.needs_matching_sound:", "if False:"),
    ("agent can invent claims", "agent/deliberate.py", "        if unknown:\n", "        if False:\n"),
    ("video made from uncommitted code", "provenance.py", "    if changes:\n", "    if False:\n"),
    ("vessel not hedged", "storyboard.py", "if any(h in lowered for h in HEDGES)", "if True"),
    ("short one-off sounds shown", "storyboard.py", "return repeat_count(row, pool) >= RULES.short_min_repeats", "return True"),
    ("broken tones shown as calls", "storyboard.py", 'or contour.get("tonal_frames", 0.0) < RULES.show_min_tonal_frames', "or False"),
    ("short calls shown alone", "storyboard.py", 'return "alone" if row["t1"] - row["t0"] >= RULES.show_alone_min_s else "group"', 'return "alone"'),
    ("short calls never shown in a group", "story.py", 'if show_grade(r) == "alone" or len(_similar_in(r, graded)) + 1 >= RULES.show_group_size', 'if show_grade(r) == "alone"'),
    ("speed-up explained in every part", "story.py", "            if sped_up:\n", "            if False:\n"),
    ("background left out of named sounds", "story.py", "                    **_background(key),\n", ""),
    ("two merged sounds called one call", "storyboard.py", 'or contour.get("gap_s", 0.0) >= RULES.contour_max_gap_s', "or False"),
    ("boat pieces shown as new finds", "story.py", "        return [r for r in rows if not _in_passage(r, passages)]", "        return rows"),
    ("next part announced before this part's sounds", "story.py", '    intro = {} if opening else {"this_part_is_about": find.tease}', '    intro = {}'),
    ("whole boat pass played", "story.py", '"t1": t0 + VESSEL_CLIP_S,', '"t1": t0 + 20.0,'),
    ("boat clip runs past the pass", "story.py", "min(middle - VESSEL_CLIP_S / 2, end - VESSEL_CLIP_S)", "middle - VESSEL_CLIP_S / 2"),
    ("close neighbours left out of a group", "story.py", '30.0 if show_grade(row) == "alone" else 0.0', "30.0"),
    ("low engine lines called whistles", "storyboard.py", 'or row.get("scale") != RULES.contour_scale', "or False"),
    ("biological sounds not shown first", "storyboard.py", "chosen = [*biological, *known, *rest][:MAX_CLOSEUPS]", "chosen = [*known, *rest, *biological][:MAX_CLOSEUPS]"),
    ("model repeat check ignored", "storyboard.py", "return int(confirmed) if confirmed is not None else confident_repeats(row, pool)", "return confident_repeats(row, pool)"),
    ("same sound shown twice", "storyboard.py", 'and not any(_same_moment(p, item) for item in known)', ""),
    ("parts may write other segments", "agent/writer.py", "extra = sorted(set(written) - set(ids))", "extra = []"),
    ("video loudness unchecked", "tools/render_video.py", "if abs(lufs - TARGET_LUFS) > LUFS_TOLERANCE:", "if False:"),
    ("video duration unchecked", "tools/render_video.py", "if abs(duration - expected_s) > DURATION_TOLERANCE_S:", "if False:"),
    ("section gaps from a bad partition", "sections.py", "b = a\n    return cuts[::-1]", "b = a - 1 if a else a\n    return cuts[::-1]"),
    ("source hash left out of the key", "workflow.py", "source = deps.runner.call(deps.tools.fingerprint, fingerprint_input)", 'source = deps.runner.call(deps.tools.fingerprint, fingerprint_input).model_copy(update={"sha256": "0" * 64})'),
]  # fmt: skip


def check(bug: tuple[str, str, str, str]) -> tuple[str, str]:
    name, relative, before, after = bug
    with tempfile.TemporaryDirectory(prefix="planted-") as raw:
        work = Path(raw)
        shutil.copytree(ROOT / "src", work / "src")
        shutil.copytree(
            ROOT / "tests", work / "tests", ignore=shutil.ignore_patterns("__pycache__")
        )
        shutil.copy2(ROOT / "pyproject.toml", work / "pyproject.toml")
        target = work / PACKAGE / relative
        source = target.read_text()
        if before not in source:
            return name, "NOT APPLIED"
        text = source.replace(before, after, 1)
        target.write_text(text)
        env = {**os.environ, "PYTHONPATH": str(work / "src")}
        outcome = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-m",
                "not slow",
                "-x",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            cwd=work,
            env=env,
            capture_output=True,
            check=False,
        )
    return name, "caught" if outcome.returncode == 1 else f"SURVIVED ({outcome.returncode})"


def main() -> int:
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check, BUGS))
    for name, verdict in results:
        print(f"{verdict:12} {name}")
    return 0 if all(verdict == "caught" for _, verdict in results) else 1


if __name__ == "__main__":
    sys.exit(main())
