# syntax=docker/dockerfile:1.7
# ---- build the review UI ----------------------------------------------------------------
FROM node:20-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- runtime: API and worker share one image ---------------------------------------------
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-deu \
    && rm -rf /var/lib/apt/lists/*
# uid 1000 matches the user Hugging Face Spaces and many PaaS hosts run containers as
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY pyproject.toml README.md alembic.ini ./
COPY docflow ./docflow
COPY evals ./evals
COPY migrations ./migrations
RUN pip install ".[postgres,ocr]"
COPY --from=ui /ui/dist ./frontend/dist
RUN mkdir -p /data && chown app:app /data
USER app
# SQLite on /data unless DOCFLOW_DATABASE_URL points at PostgreSQL (docker-compose does).
ENV DOCFLOW_DATA_DIR=/data \
    DOCFLOW_DATABASE_URL=sqlite:////data/docflow.db \
    DOCFLOW_FRONTEND_DIST=/app/frontend/dist \
    DOCFLOW_EVAL_REPORT_PATH=/app/evals/reports/latest.json \
    PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz', timeout=2)"
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn docflow.api.app:create_app --factory --host 0.0.0.0 --port ${PORT} --proxy-headers"]
