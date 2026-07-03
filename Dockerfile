# syntax=docker/dockerfile:1.7
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    UV_SYSTEM_PYTHON=1 \
    UV_HTTP_TIMEOUT=300 \
    HF_HOME=/workspace/models/huggingface \
    TORCH_HOME=/workspace/models/torch

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install easytranscriber --extra-index-url https://download.pytorch.org/whl/cu128

COPY app/transcribe.py /app/transcribe.py

ENTRYPOINT ["python", "/app/transcribe.py"]
