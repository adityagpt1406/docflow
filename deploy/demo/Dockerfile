# syntax=docker/dockerfile:1.7
# DocFlow public demo: one container with the API, an embedded worker, SQLite, OCR and the review UI.
# Build context is the repository root. Used by render.yaml (Render) and deploy/huggingface/deploy.py.

# ---- build the review UI ----------------------------------------------------------------
FROM node:20-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- runtime: API with an embedded worker, SQLite, OCR ------------------------------------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*
# Hugging Face and many hosts run containers as user id 1000.
RUN useradd --create-home --uid 1000 app && mkdir -p /data && chown app:app /data
WORKDIR /app
COPY --chown=app:app pyproject.toml README.md alembic.ini ./
COPY --chown=app:app docflow ./docflow
COPY --chown=app:app evals ./evals
COPY --chown=app:app migrations ./migrations
RUN pip install ".[ocr]"
COPY --from=ui --chown=app:app /ui/dist ./frontend/dist
USER app

# A public demo: synthetic invoices, a visitor key with the reviewer role, and limits on uploads.
# Storage is wiped when the container restarts, and the sample invoices are loaded again.
# The image starts with the offline fallback only. To run the AI agent, set these in your host's environment
# settings (Render: the service's Environment tab), then redeploy:
#   DOCFLOW_EXTRACTOR_CHAIN=openai:<model>,heuristic
#   DOCFLOW_OPENAI_BASE_URL=<the provider's OpenAI-compatible base URL>
#   DOCFLOW_OPENAI_API_KEY=<secret>
#   DOCFLOW_DEMO_SEED_DOCUMENTS=12   (every restart reads the samples again, through your API quota)
# To add an admin key, set a secret environment variable DOCFLOW_API_KEYS to
#   <your-long-random-key>:admin:Owner,demo-visitor:reviewer:Demo visitor
ENV DOCFLOW_ENV=demo \
    DOCFLOW_API_KEYS="demo-visitor:reviewer:Demo visitor" \
    DOCFLOW_DEMO_PUBLIC_KEY=demo-visitor \
    DOCFLOW_DEMO_SEED_DOCUMENTS=60 \
    DOCFLOW_DEMO_DATASET=/app/evals/datasets/invoices_v1 \
    DOCFLOW_DATA_DIR=/data \
    DOCFLOW_DATABASE_URL=sqlite:////data/docflow.db \
    DOCFLOW_AUTO_CREATE_SCHEMA=false \
    DOCFLOW_EMBEDDED_WORKER=true \
    DOCFLOW_EXTRACTOR_CHAIN=heuristic \
    DOCFLOW_MOCK_ERP_ENABLED=false \
    DOCFLOW_FRAME_ANCESTORS="" \
    DOCFLOW_MAX_DOCUMENTS=400 \
    DOCFLOW_MAX_UPLOAD_MB=5 \
    DOCFLOW_MAX_PAGES=10 \
    DOCFLOW_UPLOAD_RATE_PER_MINUTE=20 \
    DOCFLOW_FRONTEND_DIST=/app/frontend/dist \
    DOCFLOW_EVAL_REPORT_PATH=/app/evals/reports/latest.json \
    FORWARDED_ALLOW_IPS=* \
    PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn docflow.api.app:create_app --factory --host 0.0.0.0 --port ${PORT} --proxy-headers"]
