# Architecture

## The app

`make up` starts these services with Docker Compose:

| Service | What it does |
|---|---|
| `web` | FastAPI: the library, listening pages, the API for recordings and answers |
| `fetch` | Celery worker: downloads recordings added by link |
| `analyse` | Celery worker: analysis, listening pages, teasers (the image with the audio and model tools) |
| `render` | Celery worker: renders sound clips for pages on demand |
| `marks-db` | Postgres: recordings and listeners' answers |
| `queue` | Redis: the job queue |
| `storage` | SeaweedFS: an S3 bucket for recordings, pages, clips and run records |

The data folder (`VOXMARIS_DATA`, default `../vox-maris-data`) is mounted at the same path in every
container. Migrations run on start (Alembic, `src/voxmaris/app/migrations`).

## The pipeline

Every step is a tool called through one runner (`runner.py`). The runner gives each call a ledger
entry, so an interrupted run resumes without repeating finished work, plus retries, a timeout, a
spend budget and a trace (`events.jsonl`). A run writes its results to `runs/<id>/` in the data
folder.

A chunk that fails is skipped and counted. If too many fail (`max_dead_fraction` in `limits.yaml`),
the run fails: a recording whose sounds could not be found is not one without sounds. If the whale
models fail, no whale is named and the run carries a warning.

## Layers

A module may import only from layers below it. import-linter enforces this in `make check`.

```
app
cli
clips
stills | speech
nebius_run
teaser_run
workflow
agent
tools
coldopen
teaser
report | storyboard
runner | detection | sections | sources | provenance | originals
budget | trace | store
limits | errors | paths | brand
contracts
```

- `contracts`: typed records that cross layers.
- `detection`, `sections`, `sources`: finding sounds, splitting a recording into sections, and the
  registry of what may be named.
- `recordings`: a record's audio, made again from its public originals.
- `originals`: where a moment of the analysed audio is in the original files.
- `storyboard`, `teaser`, `coldopen`: what may be said, the checks on a script, the teaser's plan.
- `tools`: the units of work the runner calls (inspect, find sounds, narrate, render, ...).
- `agent`: the only package that imports `pydantic_ai`. It handles triage, choosing claims and
  writing scripts, behind a spend and turn guard.
- `nebius_run`, `stills`, `clips`, `speech`: one GPU job, and what each kind of job is asked for and
  how its results are checked. `production`: teasers in bulk (see [production.md](production.md)).
- `workflow`: runs the pipeline for one recording. `cli`: the `voxmaris` command. `app`: the
  library.
- `brand`: the logo and palette, computed from the magma spectrogram colours.

The core stays free of torch and tensorflow. Models run in the separate `workers/` environment:
`narrate.py` (Kokoro voice, checked by listening back with Whisper) and `whales.py` (Google's
humpback and multispecies whale models). `workers/stills`, `workers/wan` and `workers/speech` run in
GPU jobs.

## Data folder

```
vox-maris-data/
  recordings/    raw recordings; prepared/ holds the ones `voxmaris prepare` made
  library/       the app's working copies and listening pages
  runs/          one folder per analysis or teaser run
  backgrounds/   background clips, with places.json (clip -> place, depth)
  models/        whale models (`make whale-models`)
  maps/          pinned Natural Earth map cache
```
