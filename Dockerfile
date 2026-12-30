# Multi-stage CPU-only Linux image compatible with linux/amd64 and linux/arm64.
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

WORKDIR /app

# Install locked runtime dependencies first (excludes dev tools like pytest/onnx/ruff/mypy).
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable


FROM python:3.12-slim AS runtime

RUN groupadd --gid 1000 anti-bird \
    && useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin anti-bird \
    && mkdir -p /config /models /data/logs /data/snapshots \
    && chown -R anti-bird:anti-bird /config /models /data

WORKDIR /app
COPY --from=builder --chown=anti-bird:anti-bird /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER anti-bird

VOLUME ["/config", "/models", "/data/logs", "/data/snapshots"]

ENTRYPOINT ["anti-bird"]
CMD ["run", "--config", "/config/config.yaml"]
