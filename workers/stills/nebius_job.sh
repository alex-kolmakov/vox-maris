#!/usr/bin/env bash
# Inside a Nebius Serverless AI Job, on the course's public worker image, which has everything
# batch.py needs. The bucket is mounted at /data; pictures go to /data/$RUN_PREFIX.
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python /app/vox/batch.py /app/vox/requests.json "/data/${RUN_PREFIX:?}"
