# syntax=docker/dockerfile:1
# Phase 2 FastAPI service (`finder-lab serve`), installed with uv.
# No uv.lock is required or used: `uv sync` resolves from pyproject.toml at build time, so images
# are not reproducible yet. Once a lockfile is committed, COPY it alongside pyproject.toml and
# switch both `uv sync` calls to `uv sync --locked`.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/

# Space-separated pyproject extras. The default serves configs/generation/rag_baseline.yaml
# (bge-m3, cross-encoder reranker, Gemini); use `--build-arg EXTRAS=api` for stand-in configs.
ARG EXTRAS="api retrieval llm"

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first, so source edits don't invalidate this layer.
COPY pyproject.toml README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-install-project --no-editable $(for e in $EXTRAS; do echo "--extra $e"; done)

COPY src ./src
COPY configs ./configs
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-editable $(for e in $EXTRAS; do echo "--extra $e"; done)

RUN useradd --create-home --uid 10001 app
USER app

# Indexes are mounted at run time (-v "$PWD/artifacts:/app/artifacts:ro"); config paths resolve
# relative to /app.
EXPOSE 8000
CMD ["finder-lab", "serve", "--config", "configs/generation/rag_baseline.yaml", "--host", "0.0.0.0", "--port", "8000"]
