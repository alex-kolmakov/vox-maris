.PHONY: setup setup-media setup-ming check test gate eval-local eval-sources app worker migration

PROFILE ?= local
MODEL ?= qwen/qwen3.8-27b
CONTEXT ?= 16384
REPEATS ?= 5

setup:
	uv sync --all-extras
	uv run pre-commit install

check:
	uv run pre-commit run --all-files

# The library app: the web app (make app) and the worker that runs its jobs (make worker), each
# in its own terminal. Both start the database and the queue first. Settings: VOXMARIS_HOST (e.g.
# this machine's Tailscale address, to open it from your other devices) and VOXMARIS_PORT.
app:
	docker compose up -d --wait
	uv run python -m voxmaris.app

# Three workers, one per queue: downloads (two at a time), analyses (one at a time), and
# rendering pages and clips (two at a time, never behind an analysis).
worker:
	docker compose up -d --wait
	trap 'kill 0' INT TERM EXIT; \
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

eval-local:
	~/.lmstudio/bin/lms load $(MODEL) --context-length $(CONTEXT) -y
	uv run python evals/local_agent.py $(PROFILE) $(REPEATS); status=$$?; ~/.lmstudio/bin/lms unload --all; exit $$status

setup-media:
	uv venv workers/.venv --python 3.12
	uv pip sync --python workers/.venv/bin/python workers/requirements.lock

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
