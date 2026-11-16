# Vox Maris

Upload any hydrophone recording. The agent checks what can be done with it, then creates a page, a teaser video and a browsable library of every detected sound.

Status: foundation under construction. Development: `make setup`, then `make check`.

Licence: MIT.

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
