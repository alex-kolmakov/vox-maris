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
- **A listening page** per recording: every sound found, grouped by kind, best first. Play one and
  tap what you think made it. Answers are saved to a database and download as a Raven selection
  table.
- **Traceable sounds.** Each sound names the original file it came from, the time in that file and
  the UTC clock time, so anyone can check it against the source data.
- **Shareable sounds.** Every sound has its own link, to ask someone what it is.
- **A teaser video** (optional): a 40–50 s vertical short that opens on the recording's most striking
  call, shows where it was made and plays what was found.

| Listening page | A shared sound | On a phone |
|---|---|---|
| ![Listening page](docs/images/listening-page.jpg) | ![A shared sound](docs/images/shared-sound.jpg) | ![On a phone](docs/images/phone.jpg) |

![Teaser frames](docs/images/teaser-frames.jpg)

## Quick start

Needs Docker and [uv](https://docs.astral.sh/uv/). Recordings and results live in a data folder next
to the repository (`../vox-maris-data` by default).

```sh
make up                      # build and start the library on http://127.0.0.1:8780
make up PUBLISH=100.x.y.z    # or publish it on another address, for example a Tailscale one
make logs                    # follow the web app and the job workers
make down                    # stop it
```

Then open the library and press **Add recording** (WAV or FLAC, a file or a link).

Teasers need two more things: a language model for the script (a profile in
`src/voxmaris/models.yaml`; a local model in LM Studio by default) and a background clip for the
place or depth (see [docs/backgrounds.md](docs/backgrounds.md)). Without them a recording still gets
its listening page.

## How it works

1. **Check** the file: format, sample rate, length, silence, clipping.
2. **Detect** sounds in 10-minute chunks: everything that stands out from its own background, at two
   time-pitch resolutions, plus a separate finder for short clicks and knocks. A strict test keeps
   the clear ones. See [docs/detection.md](docs/detection.md).
3. **Name** only what the evidence allows: humpback, blue and fin whale models, vessels, snapping
   shrimp, and smooth moving-pitch calls, each by frozen rules in `src/voxmaris/sources.yaml`.
4. **Publish** the listening page, and optionally write, voice and render the teaser. See
   [docs/teaser.md](docs/teaser.md).

The language model never detects or names anything: it picks which claims to lead with and writes the
narration, and code checks every line before it is used.

## Development

```sh
make setup         # install dependencies and the pre-commit hooks
make check         # the full gate: ruff, mypy (strict), import layers, tests with coverage
make test          # tests only
make setup-media   # the separate environment for narration and the whale models
```

Python 3.12. The command line does everything the app does and more: `voxmaris run`, `voxmaris teaser`,
`voxmaris produce` (teasers in bulk, see [docs/production.md](docs/production.md)), `voxmaris report` (`--help` on each). How the code is organised is in
[docs/architecture.md](docs/architecture.md).

## Data and credits

The example recordings are from NOAA's passive acoustic archive (NCEI, Google Cloud public data).
Each recording's original files are linked from its page.

Licence: MIT.
