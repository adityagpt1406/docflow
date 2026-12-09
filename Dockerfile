# syntax=docker/dockerfile:1.7
# DocFlow in one container: API, web UI, SQLite and OCR. The model runs elsewhere (set DOCFLOW_MODEL_BASE_URL).

FROM node:20-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 app && mkdir -p /data && chown app:app /data
WORKDIR /app
COPY --chown=app:app pyproject.toml README.md ./
COPY --chown=app:app docflow ./docflow
COPY --chown=app:app evals ./evals
RUN pip install .
COPY --from=ui --chown=app:app /ui/dist ./frontend/dist
USER app
ENV DOCFLOW_DATA_DIR=/data \
    DOCFLOW_DATABASE_URL=sqlite:////data/docflow.db \
    PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/healthz', timeout=4)"
CMD ["sh", "-c", "exec uvicorn docflow.api:create_app --factory --host 0.0.0.0 --port ${PORT} --proxy-headers"]
