<p align="center"><img src="src/voxmaris/assets/logo-180.png" width="88" alt="Vox Maris logo"></p>

# Vox Maris

[![ci](https://img.shields.io/badge/ci-GitHub%20Actions-47315f)](https://github.com/alex-kolmakov/vox-maris/actions/workflows/check.yml)
[![release](https://img.shields.io/badge/release-v0.2.0-f0628c)](https://github.com/alex-kolmakov/vox-maris/releases/tag/v0.2.0)
![python](https://img.shields.io/badge/python-3.12-812581)
![licence](https://img.shields.io/badge/licence-MIT-b5367a)

Upload a hydrophone recording and Vox Maris finds the sounds in it, names the ones it has evidence
for, and gives you a listening page where people say what each sound is. It can also make a short
vertical teaser video about the recording.

**Reviewing the capstone (Standard track)?** Start at [capstone/README.md](capstone/README.md): the
problem, the run, and where the evidence for each criterion is.

![The library](docs/images/library.jpg)

## What you get

- **A library** of recordings on a map, each with its place, depth and date.
- **A listening page** per recording: every sound found, grouped by kind, the longest calls first.
  Play one and tap what you think made it. Answers are saved to a database and download as a Raven
  selection table.
- **Traceable sounds.** Each sound names the original file it came from, the time in that file and
  the UTC clock time, so anyone can check it against the source data.
- **Shareable sounds.** Every sound has its own link, to ask someone what it is.
- **A teaser video** (optional): a vertical short of 35–55 s that opens on the recording's most
  striking call, shows where it was made and plays what was found.

| Listening page | A shared sound | On a phone |
|---|---|---|
| ![Listening page](docs/images/listening-page.jpg) | ![A shared sound](docs/images/shared-sound.jpg) | ![On a phone](docs/images/phone.jpg) |

![Teaser frames](docs/images/teaser-frames.jpg)

[Watch ten teasers](https://github.com/alex-kolmakov/vox-maris/releases/tag/capstone-1) made in one production run, with the author's mark for each.

## From a link to a video

No GPU, cloud account or language model needed. You need git, [uv](https://docs.astral.sh/uv/),
ffmpeg and about 8 GB of disk. Tested on a Mac with Apple silicon; Linux has its own package list,
but this path has not been run there.

```sh
git clone https://github.com/alex-kolmakov/vox-maris && cd vox-maris
make setup setup-media whale-models

# 15 minutes from a hydrophone off Hawaii (24 MB)
curl -fLo ../reef.flac https://storage.googleapis.com/noaa-passive-bioacoustic/onms/audio/pm01/onms_pm01_20221001/audio/ONMS_PM01_671129638_20221001_002958.flac
echo '{"place": "Northwestern Hawaiian Islands", "lat": 22.66, "lon": -161.04, "depth_m": 55, "date": "1 October 2022"}' > ../reef.json
uv run voxmaris run ../reef.flac --id reef --video --meta ../reef.json --title "A reef off Hawaii"
```

The video is `../vox-maris-data/runs/reef/artifacts/video.mp4`: a minute, narrated, with the sounds
it found. Analysis and video take two to three minutes, plus the first run's download of the voice
and listening models (about 3.5 GB).

For the **vertical teaser**, give the same run any short underwater clip to play over:

```sh
uv run voxmaris teaser ../vox-maris-data/runs/reef --id reef-teaser --format vertical --agent none --background clip.mp4
```

`--agent none` writes the script from a template; a model profile from `src/voxmaris/models.yaml`
writes a better one. Making the clips too, for many recordings at once, needs GPU jobs: see
[docs/production.md](docs/production.md).

## The library

Needs Docker as well. Recordings and results live in a data folder next to the repository
(`../vox-maris-data` by default).

```sh
make up                      # build and start the library on http://127.0.0.1:8780
make up PUBLISH=100.x.y.z    # the first time only: publish it on another address (later, edit .env)
make logs                    # follow the web app and the job workers
make down                    # stop it
```

Then open the library and press **Add recording** (WAV or FLAC, a file or a link).

A teaser also needs a background clip for the place or depth (see
[docs/backgrounds.md](docs/backgrounds.md)). Its script is written by a local model in LM Studio, or
from a template with `VOXMARIS_TEASER_AGENT=none` in `.env`. Without a clip a recording still gets
its listening page. For whales to be named, run `make whale-models` once.

## How it works

1. **Check** the file: format, sample rate, length, silence, clipping.
2. **Detect** sounds in 10-minute chunks: everything that stands out from its own background, at two
   time-pitch resolutions, plus a separate finder for short clicks and knocks. A strict test keeps
   the clear ones. See [docs/detection.md](docs/detection.md).
3. **Name** only what the evidence allows: humpback, blue and fin whale models, vessels, snapping
   shrimp, and smooth moving-pitch calls, each by frozen rules in `src/voxmaris/sources.yaml`.
4. **Publish** the listening page, and optionally write, voice and render the teaser. See
   [docs/teaser.md](docs/teaser.md).

The language model never detects or names anything: it picks which claims to lead with and writes
the narration, and code checks every line before it is used.

## Documentation

| Page | What it covers |
|---|---|
| [capstone/README.md](capstone/README.md) | The capstone: the problem, the run, its results and the evidence |
| [docs/production.md](docs/production.md) | Teasers in bulk: the agent, GPU jobs on Nebius, setup, cost, what is pinned |
| [docs/teaser.md](docs/teaser.md) | What a teaser shows, and how its script and voice are checked |
| [docs/backgrounds.md](docs/backgrounds.md) | Where the underwater clips come from |
| [docs/detection.md](docs/detection.md) | How sounds are found, and how that compares with Raven |
| [docs/architecture.md](docs/architecture.md) | Services, pipeline, code layers, data folder |

## Development

Python 3.12.

```sh
make setup         # install dependencies and the pre-commit hooks
make check         # the full gate: ruff, mypy (strict), import layers, tests with coverage
make test          # tests only
make setup-media   # the separate environment for narration and the whale models
make whale-models  # download the whale models themselves (129 MB)
```

The command line does everything the app does, and more (`--help` on each):

| Command | What it does |
|---|---|
| `voxmaris run` | analyse one recording |
| `voxmaris teaser` | make a teaser from a finished analysis |
| `voxmaris prepare` | download and analyse a list of recordings |
| `voxmaris scenes` | have the agent describe the seabed at each place |
| `voxmaris produce` | make a teaser for each recording on the list, on Nebius |
| `voxmaris report` | cost, time and goals of a production run |

## Data and credits

The example recordings are from NOAA's passive acoustic archive (NCEI, Google Cloud public data)
and, for Monterey Bay, MBARI's Pacific Ocean Sound Recordings (AWS open data, CC BY 4.0). Each
recording's original files are linked from its page.

Licence: [MIT](LICENSE).
