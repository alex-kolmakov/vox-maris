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

### Listening page

`python -m voxmaris.tools.listen_page serve runs/<id> <out_dir>` opens a page for a finished run on `127.0.0.1` only. It offers every sound the detector found, best first and grouped by type (what the detector named, then clear sounds and short bursts by pitch). Identify a sound (or skip it) and the next best one of its group takes its place; the ring shows the share of the recording's real sounds you have identified, and the page says when none are left. Pictures and clips are rendered when the page asks for them. `build` writes a shareable folder with the best sounds of each group instead, and says so when it holds only part of the recording.

How a sound is marked follows bioacoustics annotation practice (Raven selection tables): each picture shows the detector's selection as a dashed box; pitch is the measured median and 5–95% band of the sound's energy (Cortopassi 2006), not the box edges, and it decides the pitch group; each answer carries a certainty (sure, probably, a guess) and an optional note ("Other" needs one); the listener can say the box cuts the sound short or holds several; and "Not a sound" takes a box that holds only noise out of the score's total. "Not sure" is a skip and does not count.

Marks go to Postgres, so nothing has to be exported: `docker compose up -d marks-db` starts a local one (port 5433, `127.0.0.1` only, data in a Docker volume), and `serve` finds it (`VOXMARIS_MARKS_DSN` or `--dsn` to point elsewhere, `--dsn off` to skip it). The table is keyed by run, annotator and the sound's own box, so marks survive a rebuilt page and several people can mark the same recording. Without the database the page keeps marks in the browser. "Download selection table" gives a Raven-style tab-separated file at any time.

### AI dive opening (optional)

`voxmaris run --video --meta place.json --dive` opens the video with a dive: one continuous clip: Earth, the place, down through the surface, then looking up while sinking. The language model writes the one-shot prompt from the coordinates (`dive_prompt.json`, hashed in the run manifest); `models.yaml` pins the video profiles, their price and licence note. The default, `still`, costs nothing: a placeholder image that shows the prompt for review, so the whole opening (narration, overlays, depth readout, sound) can be checked without credits. `--dive omni` asks Gemini Omni for real footage; a new provider (for example Wan on Nebius) is one entry in `BACKENDS`. The narrator only says where; the place card, depth readout and a disclosure tag ("AI-generated footage" for real footage) are drawn over the clip, and the recording's own sound comes in at the surface. There are no fades or cuts in the opening. Omni needs `VOXMARIS_VIDEO_KEY` (or `VOXMARIS_VIDEO_KEY_FILE`), never passed on the command line or stored in a run. `--dive-footage clip.mp4` reuses a clip you already have at no cost. If the footage cannot be made, the video falls back to the map zoom and says so in its warnings.

## evals, scripts, workers

- `evals/`: measurements that need real recordings or a model, kept out of pre-commit. `sources.py` scores every source detector against `corpus.yaml` and writes `evidence/sources.json` (`make eval-sources`); `any_file.py` runs the pipeline on one file from each recording in a manifest; `local_agent.py` runs the triage agent against a local model (`make eval-local`).
- `scripts/`: `planted_bugs.py` plants known bugs in a throwaway copy and checks that the fast tests catch each one (part of `make gate`).
- `workers/`: code that runs in its own environment, outside mypy and outside the core: `narrate.py` (speech, checked by listening back with Whisper), `whales.py` (Google whale models), and `wan/` (an old local-Wan prototype for the intro, superseded by the AI dive below; not called by the pipeline).

## Layout: code and data

- **Code** is this repository: `src/voxmaris`, `tests`, `evals`, `scripts`, `workers` (GPU and model code), `Makefile`.
- **Data** is one plain folder, never inside the repository, and not under git. Set `VOXMARIS_DATA` to its path; the default is a `vox-maris-data` folder next to the repository (found from the code, not the working directory). Every path in configs (`evals/corpus.yaml`), the command line (`--runs-dir`, `--ming-dir`) and the workers is relative to it.

```
vox-maris-data/
  recordings/held-out/     held-out recordings and manifest.csv (never tune on them)
  recordings/dev/          free-to-tune recordings
  recordings/benchmark/    the four-biome benchmark
  recordings/prototype/    the slices evals/corpus.yaml needs
  models/                  whale and SurfPerch models (models/kagglehub); Ming code and weights if you use a Ming voice
  maps/                    pinned Natural Earth map cache (VOXMARIS_MAP_DIR overrides)
  runs/                    run folders (the `--runs-dir` default)
  videos/                  shared final videos only
  archive/                 compressed legacy code
```

Virtual environments are not moved between folders: `make setup` (core) and `make setup-media` (workers) recreate them. `make eval-sources` reads `evals/corpus.yaml` and needs the recordings above.
