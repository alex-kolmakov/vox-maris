# syntax=docker/dockerfile:1.7
# The library's images, built by `make up` (see docker-compose.yml).
#   app       the web app, and the workers that download recordings and render pages and clips
#   analysis  app plus the workers' environment (narration, whale models) for `voxmaris run`
# Data, models and secrets are never in an image: the data folder is mounted at run time.

FROM python:3.12.12-slim-bookworm AS base
COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /usr/local/bin/uv
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 \
    PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
RUN useradd --create-home --uid 1000 app

# The workers' environment: the Linux lock (make lock-media-linux), CPU-only torch.
FROM base AS media
RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng \
    && rm -rf /var/lib/apt/lists/*
COPY workers/requirements-linux.lock /tmp/requirements-linux.lock
RUN uv venv /opt/workers --python /usr/local/bin/python3.12 \
    && uv pip install --python /opt/workers/bin/python -r /tmp/requirements-linux.lock \
        --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match

FROM base AS app
COPY src ./src
RUN uv sync --frozen --no-dev
# The commit the image was built from, empty if the code was not committed: teaser videos are
# only made from committed code (see provenance.require_committed).
ARG VOXMARIS_COMMIT=""
ENV VOXMARIS_COMMIT=$VOXMARIS_COMMIT
USER app
EXPOSE 8780
CMD ["python", "-m", "voxmaris.app"]

FROM media AS analysis
COPY src ./src
RUN uv sync --frozen --no-dev
COPY workers ./workers
ENV VOXMARIS_MEDIA_PYTHON=/opt/workers/bin/python
ARG VOXMARIS_COMMIT=""
ENV VOXMARIS_COMMIT=$VOXMARIS_COMMIT
USER app
CMD ["celery", "-A", "voxmaris.app.tasks", "worker", "-Q", "analyse", "-c", "1", "-n", "analyse@%h"]
