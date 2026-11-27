#!/usr/bin/env bash
# Inside a Nebius Serverless AI Job, on the course's public worker image
# (docker.io/mnrozhkov/santa-worker:v0.1.0: CUDA PyTorch, diffusers, ffmpeg; weights cache at
# /cache). Nothing is installed here: everything batch.py needs is in the image.
#   /app/vox/batch.py        workers/wan/batch.py, injected
#   /app/vox/requests.json   the clips to make, injected
#   /data                    the bucket, mounted read-write; clips go to /data/$RUN_PREFIX
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch, diffusers; print('torch', torch.__version__, '| diffusers', diffusers.__version__, '| cuda', torch.cuda.is_available())"
python /app/vox/batch.py /app/vox/requests.json "/data/${RUN_PREFIX:-intro-styles/monterey}"
