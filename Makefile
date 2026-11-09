.PHONY: setup setup-media check test gate eval-local

PROFILE ?= local
MODEL ?= qwen/qwen3.8-27b
CONTEXT ?= 16384
REPEATS ?= 5

setup:
	uv sync --all-extras
	uv run pre-commit install

check:
	uv run pre-commit run --all-files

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
	uv pip install --python workers/.venv/bin/python kokoro mlx-whisper tensorflow scipy soundfile numpy "misaki[en]" "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
