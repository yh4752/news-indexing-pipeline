# RECONSTRUCTED Source-only indexing worker; Airflow runs separately.
FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.10.7 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV PYTHONUNBUFFERED=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev
ENTRYPOINT ["/app/.venv/bin/python", "-m", "news_rag_reconstruction.index_source"]
