"""Write the narration: draft, code checks, an independent fact check, bounded revisions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.exceptions import AgentRunError, UserError
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits

from voxmaris.agent.guard import GuardedModel
from voxmaris.agent.profiles import ModelProfile
from voxmaris.agent.triage import ModelFactory
from voxmaris.budget import Budget
from voxmaris.contracts import LedgerEntry, SpanKind
from voxmaris.errors import AgentStoppedError, BudgetRefusedError
from voxmaris.limits import Limits
from voxmaris.runner import idempotency_key
from voxmaris.store import RunStore
from voxmaris.storyboard import script_issues
from voxmaris.teaser import template_script
from voxmaris.trace import Tracer

PROMPT_VERSION = "28"
_MAX_ISSUES = 20
FALLBACK_REASONING = "none"

WRITER = """\
You write the spoken narration for a one-minute teaser of one long underwater recording. The
viewer hears short clips and sees them drawn on screen while you talk. The aim is to make them
curious enough to open the page where every sound can be heard. Calm, clear and plain, like a
good science explainer. Never lie or exaggerate to hold attention.

How to write:
- Full, natural sentences. Never notes or fragments.
- Short: one idea per line. The pictures and the numbers on screen carry the detail.
- Use only the facts given for each segment. Numbers in words only, as the facts give them.

Write one line for each segment you are given. Each has a job:
- prelude: the picture opens on Earth and goes down to the place. Say where the recording was
  made (place, date) as the facts give them, and how deep (depth, zone) only if the facts give
  them. If a note is given, use it as given. Never describe the picture itself: no flying,
  falling, diving, sinking or what the water looks like.
- hook: the video opens on the sound itself, under water. One sentence that starts with the
  depth (depth) and says roughly where (a region from the place, such as "off California"), and
  that the sea there is not silent. Do not name the exact place: the next line does.
- where: after the opening, the map closes in on the place. One sentence: the listener given
  listened here, at the place, for the time given (listened_for). Leave out any part of the
  place the hook already said, such as the state or country.
- count: one short sentence with an active verb and who did it: how many separate sounds were
  picked out (separate_sounds_found), for example "Software picked out more than ...". Nothing
  else: the lines after it name the kinds, so do not name any here.
- sound: one short sentence that introduces the sound about to play as one kind among those
  found (this_kind), for example "Some are possibly a fin whale pulse." Its sound plays right
  after you speak: never "that was" or "this was". If how_many is given, say it, for example
  "But most, no model could name." The first sound line starts with "Some", never "Others".
  After "Some are" or "Others are" use a plural, never "a": "Some may be the pulse of a fin
  whale", not "Some are possibly a fin whale pulse".
  Do not describe the sound.
- intro: the busiest few seconds have just played over a picture of the whole recording. Say
  how long the recording is, and that this was its busiest moment.
- found: how many separate sounds were picked out, and what the detectors recognised
  (recognised), in a few words. If nothing was recognised, say so plainly.
- row: one short, complete sentence naming this_row and how_often, for example "Possibly a
  fin whale pulse, more than fifty times." Its sound plays right after you speak, so
  do not describe it. For sounds no detector recognised, do not guess what they are.
- parts: name the busy stretches and how much busier they are; a sound from each plays next.
- cta: invite them to listen to every sound and say what they hear. At most two clauses,
  starting with "Listen", speaking to the viewer, for example "Listen to them all, and tell us
  what you hear." Never a string of orders.

Rules:
- Never use digits, hertz, clock times, decimals, percentages or scores.
- Name a source only where the facts give one, with "probably" or "possibly" as given. Name
  nothing else: no other animals, ice, weather or places beyond the place and note given.
- Never claim what does or does not reach the hydrophone beyond the zone given.
- Never use hype: shocking, incredible, terrifying, eerie, secret, strangest.
- Never say what people do or do not know. You only know what this tool found and named.
- Never bait: no "will surprise you", no promises the video does not keep.
- Vary how lines start. Never reuse a phrase already written.
- Stay within the word budget.
"""

JUDGE = """\
You check a spoken script against the facts it was written from. Report only real problems:
a claim the facts do not support, an invented description of a sound, an invented cause,
overstated certainty, a claim about when a sound starts, stops or changes that the facts do
not give, or two lines that contradict each other. Plain wording that restates a fact is
fine. Do not report style. If nothing is wrong, return an empty list of issues.
"""


class Line(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    segment: str
    text: str = Field(min_length=1)


class ScriptDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lines: list[Line]

    def as_script(self) -> dict[str, str]:
        """The lines as {segment: text}, the shape the checks and narration take."""
        return {line.segment: line.text.strip() for line in self.lines}


class ClaimIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    segment: str
    claim: str
    problem: str


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    issues: list[ClaimIssue]


@dataclass(frozen=True)
class Writing:
    make_model: ModelFactory
    profile: ModelProfile
    store: RunStore
    tracer: Tracer
    budget: Budget
    limits: Limits


@dataclass(frozen=True)
class ScriptResult:
    script: dict[str, str]
    source: str
    open_issues: tuple[str, ...]
    revisions: int


def _settings(profile: ModelProfile, reasoning: str) -> ModelSettings:
    return ModelSettings(
        temperature=profile.temperature,
        seed=profile.seed,
        max_tokens=profile.max_tokens,
        timeout=profile.request_timeout_s,
        parallel_tool_calls=False,
        extra_body={"reasoning_effort": reasoning},
    )


def _run(agent: Agent[None, Any], prompt: str, writing: Writing, reasoning: str) -> Any:
    try:
        return agent.run_sync(
            prompt,
            model_settings=_settings(writing.profile, reasoning),
            usage_limits=UsageLimits(request_limit=writing.limits.agent_turns + 2),
        ).output
    except (AgentRunError, UserError) as exc:
        raise AgentStoppedError(f"agent failed: {type(exc).__name__}") from exc


def _guarded(writing: Writing) -> GuardedModel:
    return GuardedModel(
        writing.make_model(), writing.profile, writing.budget, writing.tracer, writing.limits
    )


def _parts(plan: dict[str, Any]) -> list[list[str]]:
    """One writing job per act, so no single call has to hold the whole script."""
    groups: dict[str, list[str]] = {}
    for segment in plan["segments"]:
        if not segment["words"]:
            continue
        groups.setdefault(segment["id"].split("_")[0], []).append(segment["id"])
    return list(groups.values())


def _part_facts(facts: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    return {"beats": {i: facts["beats"][i] for i in ids}}


def _draft_part(
    plan: dict[str, Any],
    facts: dict[str, Any],
    ids: list[str],
    done: dict[str, str],
    feedback: list[str],
    writing: Writing,
    reasoning: str,
) -> dict[str, str]:
    known = {segment["id"]: segment for segment in plan["segments"]}
    checked = {"segments": [known[i] for i in (*done, *ids) if i in known]}
    agent: Agent[None, ScriptDraft] = Agent(
        _guarded(writing),
        output_type=ScriptDraft,
        instructions=WRITER,
        retries=writing.limits.script_revisions,
    )

    @agent.output_validator
    def validate(draft: ScriptDraft) -> ScriptDraft:
        written = draft.as_script()
        extra = sorted(set(written) - set(ids))
        issues = [f"{sid}: not requested" for sid in extra]
        issues += [
            issue
            for issue in script_issues(
                {**done, **written}, checked, frozenset(facts["allowed_source_words"])
            )
            if issue.split(":")[0] in ids
        ]
        if issues:
            raise ModelRetry("Fix these and return every requested segment:\n" + "\n".join(issues))
        return draft

    segments = [{"id": i, "kind": known[i]["kind"], "word_budget": known[i]["words"]} for i in ids]
    prompt = f"SEGMENTS:\n{json.dumps(segments)}\n\nFACTS:\n{json.dumps(_part_facts(facts, ids))}"
    if done:
        prompt += f"\n\nALREADY WRITTEN, do not repeat these sentences:\n{json.dumps(done)}"
    if feedback:
        prompt += "\n\nA fact check found these problems. Fix them:\n" + "\n".join(feedback)
    draft: ScriptDraft = _run(agent, prompt, writing, reasoning)
    return draft.as_script()


def _fact_check(script: dict[str, str], facts: dict[str, Any], writing: Writing) -> list[str]:
    agent: Agent[None, Verdict] = Agent(_guarded(writing), output_type=Verdict, instructions=JUDGE)
    prompt = f"FACTS:\n{json.dumps(facts)}\n\nSCRIPT:\n{json.dumps(script)}"
    verdict: Verdict = _run(agent, prompt, writing, writing.profile.judge_reasoning)
    return [f"{i.segment}: '{i.claim}': {i.problem}" for i in verdict.issues[:_MAX_ISSUES]]


def _write_part(
    plan: dict[str, Any],
    facts: dict[str, Any],
    ids: list[str],
    script: dict[str, str],
    feedback: list[str],
    writing: Writing,
    notes: list[str],
) -> None:
    done = {key: value for key, value in script.items() if key not in ids}
    failure: AgentStoppedError | None = None
    for reasoning in (writing.profile.writer_reasoning, FALLBACK_REASONING):
        try:
            script.update(_draft_part(plan, facts, ids, done, feedback, writing, reasoning))
        except AgentStoppedError as exc:
            failure = exc
        else:
            return
    notes.append(f"{ids[0]}: {failure}")
    if not all(i in script for i in ids):
        fallback = template_script(plan)
        script.update({i: fallback[i] for i in ids})


def _write(plan: dict[str, Any], facts: dict[str, Any], writing: Writing) -> ScriptResult:
    script: dict[str, str] = {}
    notes: list[str] = []
    parts = _parts(plan)
    for ids in parts:
        _write_part(plan, facts, ids, script, [], writing, notes)
    if len(notes) == len(parts):
        return ScriptResult(template_script(plan), "template", tuple(notes), 0)
    revisions = 0
    feedback: list[str] = []
    for round_number in range(writing.limits.script_revisions + 1):
        try:
            feedback = _fact_check(script, facts, writing)
        except AgentStoppedError as exc:
            notes.append(f"fact check stopped: {exc}")
            feedback = []
            break
        if not feedback or round_number == writing.limits.script_revisions:
            break
        revisions = round_number + 1
        for ids in parts:
            relevant = [issue for issue in feedback if issue.split(":")[0] in ids]
            if relevant:
                _write_part(plan, facts, ids, script, relevant, writing, notes)
    source = "agent" if not notes else "mixed"
    return ScriptResult(script, source, (*notes, *feedback), revisions)


def write_script(plan: dict[str, Any], facts: dict[str, Any], writing: Writing) -> ScriptResult:
    """Always returns a usable script: an agent's if possible, otherwise the template."""

    class _Key(BaseModel):
        facts: str
        plan: str

    key = idempotency_key(
        f"script:{writing.profile.model}",
        PROMPT_VERSION,
        _Key(facts=json.dumps(facts, sort_keys=True), plan=json.dumps(plan, sort_keys=True)),
    )
    with writing.tracer.span(SpanKind.STEP, "write_script", idempotency_key=key) as span:
        recorded = writing.store.ledger_get(key)
        if recorded is not None and recorded.output is not None:
            span.set(cached=True)
            out = recorded.output
            return ScriptResult(
                out["script"], out["source"], tuple(out["open_issues"]), out["revisions"]
            )
        span.set(cached=False)
        try:
            result = _write(plan, facts, writing)
        except (AgentStoppedError, BudgetRefusedError) as exc:
            return ScriptResult(template_script(plan), "template", (f"writer stopped: {exc}",), 0)
        writing.store.ledger_put(
            LedgerEntry(
                key=key,
                tool="write_script",
                tool_version=PROMPT_VERSION,
                status="done",
                output={
                    "script": result.script,
                    "source": result.source,
                    "open_issues": list(result.open_issues),
                    "revisions": result.revisions,
                },
            )
        )
        return result
