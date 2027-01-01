# Vox Maris as a capstone

DataTalksClub, *Production AI Agents for Generative Media*. **Standard track.**

## The problem

Research groups have published years of underwater recordings. Almost nobody listens to them: a file
lasts hours, most of it sounds like noise, and an archive page shows a filename and a date. Vox
Maris finds the sounds in a recording and asks people to help name them. For that, someone first has
to stop and listen.

A short vertical video does that job: it opens on the recording's best sound, shows where it was
made and what was found. Making one by hand takes video, narration and care not to claim more than
the evidence allows. This project makes them in bulk: **a list of recordings in, one checked teaser
for each out.** An agent runs it.

## The run to look at

`capstone-1`, 27 December 2026: ten recordings and two spares in, ten teasers in the bucket. One
spare, Monterey, took the place of Fram Strait, whose teaser came out too short.

**[Watch all ten teasers](https://github.com/alex-kolmakov/vox-maris/releases/tag/capstone-1)**, including the five the author failed.

| Goal, written before the run had made a teaser ([slo.yaml](../src/voxmaris/slo.yaml)) | Result | |
|---|---|---|
| At least 90% published | 10 of 10 | met |
| At most $0.40 per teaser | $0.18 | met |
| 95% within 20 minutes of work each | 57 minutes | **missed**: the judge often gave no answer and was asked again |

The author then marked each finished teaser once. **The automatic checks had passed 10 of 10; the
author passed 5.** All five fails were for clips that moved too fast and shook, which no check
looked for at the time.

Counting only the five the author passed, a teaser cost $0.35.

**Two differences from what this repository makes today.** Monterey was analysed by an experimental
version of the sound finder that was never merged. Its teaser says "more than nine thousand five
hundred" sounds; the submitted code finds 7,868, and [records.jsonl](records.jsonl) has a new script
that says so. Clips now play at their own frame rate and are longer, so a rebuilt teaser doesn't
match the published one frame by frame. The second spare, from the Weddell Sea, was never used and
is no longer in the records: its archive offers no direct link to the files.

## The checks against a person

| Check | Marked by the author | Bad ones caught | Good ones wrongly rejected |
|---|---|---|---|
| Vision model on stills (DeepSeek V4.1 Flash) | 15 stills | 3 of 7 | 0 of 8 |
| Speed limit on clips, added after `capstone-1` | 19 clips | 8 of 9 | 2 of 10 |

- The vision model sees what doesn't belong (it caught all three intruders in earlier clips: a man,
  a hand and a fish). It misses more than half of what a person rejects.
- The speed limit was chosen on the same 19 clips it is scored on, so expect it to do worse on new
  ones.
- A second run, `capstone-2`, with longer clips and the speed limit, was stopped unfinished: its
  first job had six of ten clips rejected by plain measurements, and the hosted judge had become too
  slow to answer about the others.

## Where the evidence is

| Criterion | Evidence |
|---|---|
| Problem | above |
| End to end on Nebius | [records.jsonl](records.jsonl) in; pictures, narration and clips made in seven GPU jobs, analysis and assembly on a laptop; job ids, tries and bucket addresses in [capstone-1-production.json](evidence/capstone-1-production.json) |
| Agent | [producer.py](../src/voxmaris/agent/producer.py): six tools. It submits jobs, gets ids back and decides again; its state is kept by [production.py](../src/voxmaris/production.py) |
| Image | Z-Image, [workers/stills](../workers/stills) |
| Audio | Kokoro, checked by Whisper, [workers/speech](../workers/speech) |
| Video | Wan 2.2 TI2V-5B from the accepted still, [workers/wan](../workers/wan) |
| Cost | per teaser and per step, rejected tries included: [capstone-1-metrics.json](evidence/capstone-1-metrics.json), and how it is divided: [production_report.py](../src/voxmaris/production_report.py) |
| Reliability | the run was killed while job `aijob-e00bt5qaf1wd9cvhcs` was running and carried on with the same job: one "submitted" and several "job ended" entries for it in the log of [capstone-1-production.json](evidence/capstone-1-production.json). Tests: [test_production.py](../tests/unit/test_production.py) |
| Observability | [dashboard](evidence/capstone-1-dashboard.html) (download and open it) with a trace per recording; every step and model call in [capstone-1-events.jsonl](evidence/capstone-1-events.jsonl) |
| Reproducibility | [from a link to a video](../README.md#from-a-link-to-a-video) without any account; [docs/production.md](../docs/production.md): the whole run, with setup, model API, bucket and what is pinned; [.env.example](../.env.example) |
| Quality against people | above, and the marks for `capstone-1`: [teaser-labels.json](evidence/teaser-labels.json) |
| Sharing | to come |

## Without a cloud account

To get a real video from a public recording, see [the README](../README.md#from-a-link-to-a-video).
To see the agent work:

```sh
make setup
uv run pytest tests/unit/test_production.py
```

The agent works through a small production, including a killed run, a lost job and a judge that
never answers. Nebius, the bucket and the models are stand-ins.
