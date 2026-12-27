.PHONY: setup setup-media whale-models setup-ming check test gate eval-sources app worker migration lock-media-linux up down logs bucket-keys

setup:
	uv sync --all-extras
	uv run pre-commit install

check:
	uv run pre-commit run --all-files

# The whole library in Docker (docker-compose.yml): builds the images and starts every service;
# they restart by themselves, also after a reboot. The first run writes .env: the data folder,
# the Hugging Face cache, and the address to publish the library on (PUBLISH=..., for example
# this machine's Tailscale address; 127.0.0.1 if not given). Images built from uncommitted code
# run, but make no teaser videos: a video records the commit that made it.
PUBLISH ?= 127.0.0.1
COMMIT = $(shell git status --porcelain | grep -q . || git rev-parse HEAD)

up: .env bucket-keys
	VOXMARIS_COMMIT=$(COMMIT) docker compose up -d --build
	@test -n "$(COMMIT)" || echo "note: uncommitted changes, so this build makes no teaser videos"

down:
	docker compose down

logs:
	docker compose logs -f --tail=100 web fetch render analyse

# Adds what is missing, so a .env copied from .env.example for GPU jobs works too.
.PHONY: .env
.env:
	@touch .env
	@grep -q '^VOXMARIS_DATA=' .env || echo "VOXMARIS_DATA=$(abspath ../vox-maris-data)" >> .env
	@grep -q '^HF_CACHE=' .env || echo "HF_CACHE=$(HOME)/.cache/huggingface" >> .env
	@grep -q '^VOXMARIS_PUBLISH=' .env || echo "VOXMARIS_PUBLISH=$(PUBLISH)" >> .env

# The bucket's keys, made at random once and kept only in .env (which git ignores).
bucket-keys: .env
	@grep -q '^VOXMARIS_S3_KEY=' .env || { \
		printf 'VOXMARIS_S3_KEY=%s\nVOXMARIS_S3_SECRET=%s\n' "$$(openssl rand -hex 12)" "$$(openssl rand -hex 24)" >> .env; \
		echo "added the bucket's keys to .env"; }

# For working on the code without the app images: the web app (make app) and the workers (make
# worker), each in its own terminal, on the database, the queue and the bucket in Docker, with the
# settings in .env. Stop the app containers first (make down).
DEV = set -a && . ./.env && set +a && export VOXMARIS_S3_ENDPOINT=http://$${VOXMARIS_PUBLISH}:8333 &&

app: .env bucket-keys
	docker compose up -d --wait marks-db queue storage
	$(DEV) uv run python -m voxmaris.app

# Three workers, one per queue: downloads (two at a time), analyses (one at a time), and
# rendering pages and clips (two at a time, never behind an analysis).
worker: .env bucket-keys
	docker compose up -d --wait marks-db queue storage
	$(DEV) trap 'kill 0' INT TERM EXIT; \
	uv run celery -A voxmaris.app.tasks worker -Q fetch -c 2 -n fetch@%h --loglevel=INFO & \
	uv run celery -A voxmaris.app.tasks worker -Q render -c 2 -n render@%h --loglevel=INFO & \
	uv run celery -A voxmaris.app.tasks worker -Q analyse -c 1 -n analyse@%h --loglevel=INFO

# A new migration from changes to the library's table (app/db.py). Read it before committing.
migration:
	test -n "$(MSG)" || (echo 'say what changed: make migration MSG="..."' && exit 1)
	uv run python -m voxmaris.app.migrate new "$(MSG)"

test:
	uv run pytest --cov

gate:
	uv run pytest --cov
	uv run python scripts/planted_bugs.py

# The workers' Linux environment (the analysis image): the Mac lock without the Apple-only mlx
# packages, with faster-whisper for the listen-back and CPU-only torch, for Linux on ARM.
lock-media-linux:
	grep -v -E '^(mlx|mlx-metal|mlx-whisper)==' workers/requirements.lock > workers/requirements-linux.in
	echo 'faster-whisper==1.2.1' >> workers/requirements-linux.in
	uv pip compile workers/requirements-linux.in --python-version 3.12 \
		--python-platform aarch64-manylinux_2_28 --index https://download.pytorch.org/whl/cpu \
		--index-strategy unsafe-best-match --no-annotate -o workers/requirements-linux.lock

setup-media:
	uv venv --allow-existing workers/.venv --python 3.12
ifeq ($(shell uname -s),Darwin)
	uv pip sync --python workers/.venv/bin/python workers/requirements.lock
else
	uv pip sync --python workers/.venv/bin/python workers/requirements-linux.lock \
		--index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
endif

# Google's humpback and multispecies whale models (from Kaggle, no account needed),
# where workers/whales.py looks for them. Without them no whale is ever named.
DATA = $(or $(VOXMARIS_DATA),$(abspath ../vox-maris-data))
WHALES = humpback-whale/tensorFlow2/humpback-whale/1 multispecies-whale/tensorFlow2/default/2
whale-models:
	@set -e; for model in $(WHALES); do \
		into="$(DATA)/models/kagglehub/google/$$model"; \
		test -f "$$into/saved_model.pb" && continue; mkdir -p "$$into"; \
		curl -sSfL "https://www.kaggle.com/api/v1/models/google/$$model/download" | tar -xz -C "$$into"; \
		echo "$$into"; done

# Narration uses Kokoro (the default voice, bf_emma), which the workers environment has. A Ming
# voice (US_Emma, ...) is optional: it runs in the Ming-3.0-tts environment. Point MING_PYTHON at
# its python; then run with --voice US_Emma --speech-python (or set VOXMARIS_SPEECH_PYTHON). The
# Ming code and weights are read from $$VOXMARIS_DATA/models unless --ming-dir says otherwise.
# This adds the Whisper listen-back check to it.
setup-ming:
	test -n "$(MING_PYTHON)" || (echo "set MING_PYTHON=<python of the Ming environment>" && exit 1)
	uv pip install --python $(MING_PYTHON) mlx-whisper==0.4.3

eval-sources:
	uv run python evals/sources.py
