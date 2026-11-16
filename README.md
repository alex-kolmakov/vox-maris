# Vox Maris

Upload any hydrophone recording. The agent checks what can be done with it, then finds and ranks the sounds in it, and makes a short narrated teaser video about what it found.

Licence: MIT.

## What a run does

`voxmaris run <recording> --id <name>` runs, or resumes, one recording:

1. Checks the file (format, sample rate, length, silence, clipping). Difficult recordings stop at `needs_triage`, or go to a model with `--agent <profile>`.
2. Measures and analyses the recording in chunks, finds the sounds, and writes them ranked (`sounds.json`) with a table Raven can open (`selections.txt`).
3. With `--video`: splits the recording into sections, attributes sounds to the sources in `sources.yaml` only where a detector has evidence, writes a plan and a script, narrates it, and renders `video.mp4` with a `youtube.json` and a thumbnail.

Every step is a tool called through one runner, which gives each call a ledger entry (so an interrupted run resumes without repeating finished work), retries, a timeout, a budget and a trace. Results go in a run folder under the data folder (see below).

## Architecture

Layers, from the bottom; a module may import only from layers below it (enforced by import-linter):

```
contracts
limits | errors | paths
budget | trace | store
runner | detection | sections | sources | provenance
report | storyboard
teaser
tools
agent
workflow
cli
```

- `contracts`: the typed records that cross layers (run summary, findings, source reference).
- `runner`: executes tools with idempotency, retries, timeouts, budget and tracing.
- `detection`, `sections`, `sources`: sound finding, splitting into sections, the registry of sounds that may be named.
- `storyboard`: what may be said about a recording, and the checks on a spoken script. `teaser`: the plan the video follows.
- `tools`: the units of work the runner calls (inspect, measure, find sounds, narrate, render video, ...).
- `agent`: the only package that imports `pydantic_ai`: triage, claim deliberation and script writing, behind a spend and turn guard.
- `workflow`: runs the pipeline for one record. `cli`: the `voxmaris` command.

The core stays free of torch, tensorflow and transformers. Models run in the separate `workers/` environment.

## Development

```
make setup    # uv sync, and install the pre-commit hooks
make check    # the whole gate: ruff, mypy (strict), import layers, tests with a 90% coverage floor
make test     # tests with coverage only
make gate     # tests plus scripts/planted_bugs.py
make setup-media   # the workers' environment (workers/.venv) for narration and whale models
```

Python 3.12. `voxmaris run --video` requires the repository to be committed, so a video can be traced to the code that made it.

## evals, scripts, workers

- `evals/`: measurements that need real recordings or a model, kept out of pre-commit. `sources.py` scores every source detector against `corpus.yaml` and writes `evidence/sources.json` (`make eval-sources`); `any_file.py` runs the pipeline on one file from each recording in a manifest; `local_agent.py` runs the triage agent against a local model (`make eval-local`).
- `scripts/`: `planted_bugs.py` plants known bugs in a throwaway copy and checks that the fast tests catch each one (part of `make gate`).
- `workers/`: code that runs in its own environment, outside mypy and outside the core: `narrate.py` (speech, checked by listening back with Whisper), `whales.py` (Google whale models), and `wan/` (an unfinished prototype for an AI-generated intro; not called by the pipeline).

## Layout: code and data

- **Code** is this repository: `src/voxmaris`, `tests`, `evals`, `scripts`, `workers` (GPU and model code), `Makefile`.
- **Data** is one plain folder, never inside the repository, and not under git. Set `VOXMARIS_DATA` to its path; the default is a `vox-maris-data` folder next to the repository (found from the code, not the working directory). Every path in configs (`evals/corpus.yaml`), the command line (`--runs-dir`, `--ming-dir`) and the workers is relative to it.

```
vox-maris-data/
  recordings/held-out/     held-out recordings and manifest.csv (never tune on them)
  recordings/dev/          free-to-tune recordings
  recordings/benchmark/    the four-biome benchmark
  recordings/prototype/    the slices evals/corpus.yaml needs
  models/                  Ming code and weights, whale and SurfPerch models (models/kagglehub)
  maps/                    pinned Natural Earth map cache (VOXMARIS_MAP_DIR overrides)
  runs/                    run folders (the `--runs-dir` default)
  videos/                  shared final videos only
  archive/                 compressed legacy code
```

Virtual environments are not moved between folders: `make setup` (core) and `make setup-media` (workers) recreate them. `make eval-sources` reads `evals/corpus.yaml` and needs the recordings above.
