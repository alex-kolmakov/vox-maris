# Homework 3: what was run (21 December 2026)

Run `hw3-whales-1`, project in eu-north1, Spot H100 (`gpu-h100-sxm`, `1gpu-16vcpu-200gb`),
the course worker image `mnrozhkov/santa-worker:v0.1.0`. Idea: each child watching a whale
from a boat.

## Answers

| Question | Answer |
|---|---|
| Q1, minutes from first submission to the end | **43.2** (15:09:10 to 15:52:24 UTC, including a 20-minute pause, below) |
| Q2, most Spot Jobs at once | **2** |
| Q3, estimated cost including recovery and reviews | **$0.97** ($0.959 GPU + $0.015 judge) |
| Q4, saved pictures the replacement drew again | **0** |

`summary.json` has the homework template; `run-details.json` has the Job IDs, groups, verdicts
and the resume check.

## Plan and limits (set before launch)

- 4 groups of 50 orders, at most 2 Jobs at once (the account has 2 preemptible VMs).
- `g1` ran the course's pausing worker: it saved 5 pictures and waited; `run.py` cancelled it.
- Budget $5, deadline 120 min, minimum judge pass rate 50% (from 20 verdicts on).

## What happened

| Job | Orders | Result |
|---|---|---|
| g1 `aijob-e00wbtnadtkagm7k2q` | k01–k50, pausing worker | Cancelled after 5 PNGs (k01–k05) |
| g2 `aijob-e00e5fvafdhrgqmtzj` | k51–k100 | 50 PNGs |
| g1-resume `aijob-e00drm1aa0x52gq4wc` | the 45 missing from g1 | 45 PNGs |
| g3 `aijob-e00ex6721j7sbssr81` | k101–k150 | 50 PNGs |
| g4 | k151–k200 | **Not submitted: the pass-rate limit stopped the run** |

150 of 200 orders have a complete picture; 9 passed the judge.

**Interrupt and resume.** The replacement was given only the 45 missing IDs. Its own timing file
(`metrics_batch.json`) lists exactly those 45; none of the 5 saved IDs. The 5 original PNGs have
the same SHA-256 fingerprints and timestamps after recovery.

**Cost.** Create-to-finish time of all four Jobs (0.495 GPU-hours, the cancelled one included)
at the Spot rate read from the Nebius Spot price API that day ($1.935 per H100-hour), plus judge
tokens at the course's Gemma price ($0.10 / $0.30 per million). Disks, storage and the few
judge calls made while debugging (well under a cent) are not included. Check Billing → Usage.

## What went wrong, in order

1. **The judge crashed on its first call.** Token Factory's Gemma rejects two system messages
   in a row ("Conversation roles must alternate"), and pydantic-ai's `PromptedOutput` sends its
   format prompt as a second one. Same with the course's pinned library versions. `run.py`
   builds the same judge (model, instructions, `Review` schema) with `NativeOutput`, so the
   schema goes only through `response_format`. The run was restarted; the course helpers
   reopened the same Jobs.
2. **Prompt v1 failed almost everything.** The "watercolour" style made Sana sign most pictures
   in a corner, which the judge reads as lettering; a "breaching" humpback became only a splash.
   The run was paused with no Job active (about 20 minutes, inside Q1). For the 145 orders not
   yet drawn the prompt changed to a clean digital style, unsigned, whole whale in view
   (`make_orders.py`, `V1_IDS`). The brief changed from the exact species to "a whale", and all
   pictures were judged again with it. The pass-rate floor moved to each v2 group on its own.
3. **Prompt v2 fixed the signatures but the judge still failed nearly all.** g1-resume passed
   2/45, which stopped the run (g3 had already finished; g4 was never sent). g3: 0/50.
   Looking at the pictures, most show a child and a large whale clearly. The judge fails them
   on details of the "Storybook scene" line, which in the homework's brief is the whole prompt:
   the child's age, "leaning on the rail", one child not two, the exact species, a spout.

| Prompt | Pictures | PASS |
|---|---|---|
| v1 (watercolour) | 55 | 7 |
| v2 (clean digital) | 95 | 2 |

## What I would change

- Keep the scene line short in the brief, or tell the judge only the Must-show list decides.
  With the full prompt in the brief it grades the prompt, not the order.
- Test prompt and judge on one small Job before the batch: about $0.25 and 8 minutes.
- Ask Sana for less: one whale species per picture that it can draw, no ages, no poses.
