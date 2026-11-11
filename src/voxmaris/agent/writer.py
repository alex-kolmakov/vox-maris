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
from voxmaris.story import template_script
from voxmaris.storyboard import script_issues
from voxmaris.trace import Tracer

PROMPT_VERSION = "19"
_MAX_ISSUES = 20
FALLBACK_REASONING = "none"

WRITER = """\
You write the spoken narration for a calm, educational video that takes a curious viewer
through one long underwater recording. They hear the sounds and see them drawn on screen while
you talk. Write the way a good nature documentary or science explainer is narrated: a person
explaining, clearly and warmly, to one listener. Never lie or exaggerate to hold attention.

How to write:
- Full, connected sentences that sound natural read aloud. Never a list of notes or fragments
  such as "Same pitch. Same length. Two hours apart."
- One idea per sentence, and one main idea per line.
- Tell the viewer what to listen for before or while the sound plays; then let the sound speak.
- Explain, do not only label: use background and how_we_know to say why the sound is like it is.
- Mention at most one measurement (pitch, lasts, found_apart_by) in a line, and only if it
  helps the viewer hear something.
- If played_faster is given, say plainly, once, that the sound was sped up so it can be heard.
- Ask a question only if the narration then answers it, or the viewer can answer it by listening.
- When this_part_is_about is given, the viewer is starting a new part: open the line by
  introducing it in a few words, without naming its source. Never announce later parts.

Write one line for each segment you are given. Each has a job:
- hook: the viewer has just heard a sound, cold. In one or two sentences, make them curious
  about it. Do not name what made it, and do not say whether it is known. If
  this_tool_could_not_name_it, never suggest an answer is coming. Do not introduce the video.
- map: the whole recording in one picture. Say in plain words how to read it
  (how_to_read_the_picture), then what the next minutes hold: one or two of
  you_may_mention_one_or_two in your own words; never the full list.
- listen: one short sentence that introduces this_part_is_about. The sound plays right after
  you speak, so do not describe it yet.
- reveal: what this sound probably or possibly is, how we know, and what is known about such
  sounds (background).
- examples, more: more sounds like the one just named are played. Give the viewer listen_for
  as something to notice, and say how far apart in the recording they were found.
- scene: what this background sound is, how it is made (background), what to listen for.
- compare: what to listen for between before and after.
- dots: how often this sound returns across the recording, as the dots show.
- game: a short invitation to compare the two sounds. Then the viewer listens and thinks.
- game_answer: what they should have noticed.
- rise: what happens over these minutes, and what makes such a sound (background).
- close: bring back the opening sound, described only with the facts given. Say once, in one
  sentence, what this tool could not name.
- cta: invite them to the page to listen to every sound and mark what they think it is.

Rules:
- Never call a sound "the sound from the start"; that line is added for you where it is true.
- Never tell the viewer a sound is interesting or worth tracking; say what to listen for.
- Never use digits, hertz, clock times, decimals, percentages or scores. Numbers in words are
  fine where the facts give them.
- Name a source only where the facts give one: "probably" or "possibly" as the facts say.
  Name nothing else: no other animals, ice, weather or places.
- Use only the facts. Do not invent how something sounds or what caused it.
- Never use hype: shocking, incredible, terrifying, eerie, secret, strangest.
- Never say what people do or do not know ("nobody knows", "no person has checked"). You only
  know what this tool could or could not name.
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
        fallback = template_script(plan, facts)
        script.update({i: fallback[i] for i in ids})


def _write(plan: dict[str, Any], facts: dict[str, Any], writing: Writing) -> ScriptResult:
    script: dict[str, str] = {}
    notes: list[str] = []
    parts = _parts(plan)
    for ids in parts:
        _write_part(plan, facts, ids, script, [], writing, notes)
    if len(notes) == len(parts):
        return ScriptResult(template_script(plan, facts), "template", tuple(notes), 0)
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
            return ScriptResult(
                template_script(plan, facts), "template", (f"writer stopped: {exc}",), 0
            )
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
