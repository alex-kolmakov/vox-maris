# Producing teasers in bulk

Two commands take a list of recordings and give back a finished teaser for each:

```sh
uv run voxmaris prepare capstone/records.jsonl
uv run voxmaris produce capstone/records.jsonl --id my-run --spares monterey-mars --go
```

`prepare` downloads and analyses the recordings on this computer. `produce` makes the media on
Nebius.

Without `--go`, `produce` only shows what the run would need. If it is stopped or killed, the same
command carries on. With `--reuse <run id>` it takes the accepted stills and narration of an earlier
run and makes only clips and teasers.

## What happens

```
records.jsonl + finished analyses (sounds, script)
  -> still    Z-Image            2 candidates each; plain checks, then the judge
  -> clip     Wan 2.2 TI2V-5B    starts from the accepted still; checked the same way
  -> speech   Kokoro             Whisper listens back to every line
  -> teaser   ffmpeg, no GPU     clip + narration + the real sound; last checks; uploaded
```

- **The agent decides** (`agent/producer.py`, words in `prompts/producer.yaml`). Its tools are
  `overview`, `submit_job`, `wait_for_job`, `collect_job`, `swap_recording` and `assemble_teasers`.
- **Code allows** (`production.py`): tries per recording, one job at a time, spending ceilings, no
  swap while tries are left. A refused step comes back to the agent as a sentence with the reason.
- **Each GPU stage is one Nebius job for all recordings that need it,** so a model loads once.
- **Nothing passes without an answer.** If the judge stays silent, the picture is not accepted.

## Killing and resuming

`production.json` is written before a job is billed and after every step. On a restart, a running
job is found by its id, files already fetched and verdicts already given are kept, and only what is
missing is done. A job that lost its machine is submitted again and costs no try; after three, a
person has to look.

## Setting it up

1. `make setup setup-media whale-models`, ffmpeg, and the [Nebius CLI](https://docs.nebius.com/cli)
   with a profile.
2. A bucket and a subnet in one Nebius project in `eu-north1` (the region is fixed in the code), and
   an access key for the bucket.
3. `cp .env.example .env`, fill it in, `set -a && . ./.env && set +a`.
4. Your spending ceilings in dollars, in `spend-limits.json` in the data folder:
   `{"gpu": 15, "token_factory": 15, "total": 20, "token_factory_before": 0}`. No job starts without
   it.
5. `uv run voxmaris prepare capstone/records.jsonl`. It downloads about 4 GB, joins and cuts each
   recording exactly as it was, refuses audio with another checksum, and checks that each analysis
   finds what the record says. Every recording should end as `ready`. No GPU; allow about an hour.
   Try one first with `--only adeon-sav`.

`capstone-1` cost $1.77 and took 3.9 hours, stops and restarts included.

To see the whole flow without a cloud account, run `uv run pytest tests/unit/test_production.py`:
the agent works through a small production in which Nebius, the bucket and the models are stand-ins.

## Your own recordings

A record needs `id`, `place`, `lat`, `lon`, `depth_m`, `date`, and `originals`: the https links its
audio is joined from, in order. `from_s` and `seconds` take a part of it. After `prepare`, run
`voxmaris teaser` once for each recording to get its script (see [teaser.md](teaser.md)), or put the
lines in the record as `script`. `voxmaris scenes <records.jsonl> --id <name>` has the agent write
what lies on each seabed (`biome`), and decide if coral belongs there. Read its answers before
producing.

## Cost, time and goals

```sh
voxmaris report --id my-run
```

writes `report/metrics.json` and `report/dashboard.html` in the run's folder: the share published,
p95 time and cost per teaser against the goals in `slo.yaml`, every GPU job, and a trace per
recording with the time and dollars of each step, rejected tries included.

## What is pinned

| What | Where |
|---|---|
| Recordings: links to the originals, the part used, a checksum of the audio | `capstone/records.jsonl` |
| Scripts and seabed descriptions | `capstone/records.jsonl` |
| Revisions of the GPU models | `workers/*/batch.py` |
| Prompts | `src/voxmaris/prompts/`; every request carries the fingerprint of its file |
| Seeds | from the recording's id and the try number |
| Judge and agent model | `src/voxmaris/models.yaml` |
| Python packages | `uv.lock`, `workers/*.lock` |
| Job image | `santa-worker:v0.1.0`, in `nebius_run.py` |
