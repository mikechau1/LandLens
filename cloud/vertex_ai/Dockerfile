# Training image for the GPU and CPU pipeline. Build it from the repository root.
FROM python:3.12-slim-bookworm

RUN pip install --no-cache-dir uv==0.13.15
ENV UV_LINK_MODE=copy UV_NO_CACHE=1 PYTHONUNBUFFERED=1
# Where Google Cloud mounts the NVIDIA driver; the plain Python image does not set this.
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64 NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --extra cu126 --no-install-project

COPY splits splits
COPY src src
RUN uv sync --locked --extra cu126

COPY configs configs
COPY scripts/download_data.py scripts/train.py scripts/evaluate.py scripts/
COPY cloud/vertex_ai/steps.py cloud/vertex_ai/steps.py

ARG SOURCE_COMMIT=unknown
ENV LANDLENS_SOURCE_COMMIT=$SOURCE_COMMIT PATH="/app/.venv/bin:$PATH"
