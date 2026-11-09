.PHONY: setup check test gate

setup:
	uv sync --all-extras
	uv run pre-commit install

check:
	uv run pre-commit run --all-files

test:
	uv run pytest --cov

gate:
	uv run pytest --cov
