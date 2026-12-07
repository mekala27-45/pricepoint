# Serving image for the FastAPI prediction service.
# Build from the repository root: docker build -f packages/serve/Dockerfile .
# Base images are pinned by tag and index digest. Update both parts together.
FROM ghcr.io/astral-sh/uv:0.11.33@sha256:77280f2f771df71f90786c314fe1bbc1e023feac652969bbf139c280babf2eb7 AS uv
FROM python:3.12.14-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e AS python-base

FROM python-base AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.12
WORKDIR /app
# Locked third-party dependencies first, so a source change reuses this layer.
# Every workspace pyproject is needed for uv to check the lock file.
COPY pyproject.toml uv.lock .python-version ./
COPY packages/core/pyproject.toml packages/core/
COPY packages/data/pyproject.toml packages/data/
COPY packages/models/pyproject.toml packages/models/
COPY packages/monitor/pyproject.toml packages/monitor/
COPY packages/serve/pyproject.toml packages/serve/
RUN uv sync --locked --no-dev --package pricepoint-serve --no-install-workspace
# Only the packages on the serving path. They are installed as wheels, so the
# runtime stage needs the virtual environment and not the source tree.
COPY packages/core/src packages/core/src
COPY packages/data/src packages/data/src
COPY packages/models/src packages/models/src
COPY packages/serve/src packages/serve/src
RUN uv sync --locked --no-dev --package pricepoint-serve --no-editable

FROM python-base AS runtime
LABEL org.opencontainers.image.source="https://github.com/mekala27-45/pricepoint"
# LightGBM needs the GNU OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid 10001 pricepoint \
    && useradd --uid 10001 --gid 10001 --no-log-init --create-home \
        --shell /usr/sbin/nologin pricepoint
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
# The registry and panel stay owned by root. The service user can read them
# but cannot change the model it serves.
COPY artifacts/registry /app/artifacts/registry
COPY artifacts/serving_panel.parquet /app/artifacts/serving_panel.parquet
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PRICEPOINT_REGISTRY=/app/artifacts/registry \
    PRICEPOINT_PANEL=/app/artifacts/serving_panel.parquet \
    PRICEPOINT_SHADOW=true
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"]
CMD ["/app/.venv/bin/uvicorn", "pricepoint_serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
