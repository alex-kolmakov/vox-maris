# Homework 2: media agent (13 December 2026)

Module 2 of DataTalksClub's "Production AI Agents for Generative Media". Due 14 December 2026, 23:59 UTC.

## What it does

A PydanticAI agent runs on a Nebius Token Factory model and gets GPU work as tools. Code, not the
prompt, sets the limits and cleans up.

- **Endpoint** (notebook 03, part 1): the agent starts Sana on a spot H100, makes one keyframe and
  stops it.
- **Job** (notebook 03, part 2): up to 4 keyframe options in one Job, so the model loads once.
- **Judge** (notebook 04): a separate agent returns `PASS` or `RETRY`. No video without a `PASS`.
  Image and video generation are replayed here, so it needs no GPU.

The notebooks and helpers are the course's (MIT), in `homework/module2/`, apart from the app.

## Changes from the course notebooks

- The idea is Leo's birthday card (red bicycle), as the homework asks.
- The Job agent is told to write 6 prompts, to see the limit of 4 work.
- The Job's running time and `len(options)` are printed.
- Questions 4 to 6 are added as cells at the end of notebook 04.
- Saved outputs: resource IDs and the Endpoint address are removed, image previews are smaller.

## Results

| Question | Result |
|---|---|
| Q1, tool calls with an Endpoint | 3 (start, generate, stop) |
| Q2, images made by the Job | 4 (the call with 6 prompts was refused first) |
| Q3, cost per image | 211.5 s at $2.07/h, 4 images: about $0.03 |
| Q4, passes with the shorter brief | 2 of 3 (the signed image passes) |
| Q5, verdicts matching the reference | 15 of 15 |
| Q6, reviews with one batch | 2, and no video |

Judge model: `zai-org/GLM-5.3-Flash`. In the model comparison it and Nemotron got 3 of 3;
`MiniMaxAI/MiniMax-M3.1-Flash` answered "model not found".

GPU cost, estimated from running times at $2.07/h (not the bill): Endpoint about $0.16 for one
image, Job $0.12 for four. Nothing was left running.

## What went wrong on the way

- Token Factory has its own balance. The first run stopped with HTTP 402 until it was topped up.
- The AWS CLI was not installed, so it is a dependency of this folder.

## Run it

```sh
cd homework/module2
uv sync
# .env: NEBIUS_API_KEY (Token Factory) and BUCKET; AWS keys for the bucket in the shell
# judge-fixtures/: download from the course repository, Module 2 assets
uv run jupyter lab
```

## Not done yet: the same for Vox Maris

- A clip judge that looks at frames. Two Homework 1 clips show a dark object at the frame edge
  and passed the motion check, so the brief must rule it out.
- Still image first (Sana), judged, then Wan 2.2 5B image-to-video, so rejected pictures cost
  an image and not a video.
- 5 assets with at most 2 retries, with the pass rate and cost per accepted asset.
