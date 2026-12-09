.PHONY: install dev ui worker test test-ui lint eval eval-gate eval-llm dataset demo build-ui migrate docker-up deploy-hf space-bundle clean

install:          ## Python (editable, with dev tools) and UI dependencies
	pip install -e ".[dev]"
	cd frontend && npm ci

dev:              ## API on :8000 with an embedded worker (serves the built UI if present)
	uvicorn docflow.api.app:create_app --factory --reload --port 8000

ui:               ## UI dev server on :5173 with hot reload (proxies /api to :8000)
	cd frontend && npm run dev

worker:           ## standalone worker (production runs several)
	docflow-worker

test:             ## backend tests with coverage
	pytest --cov=docflow --cov-report=term-missing

test-ui:          ## UI unit tests and type-check
	cd frontend && npm test && npm run typecheck

lint:
	ruff check docflow evals tests

dataset:          ## regenerate the labelled synthetic dataset (deterministic)
	python -m evals.generate_dataset --out evals/datasets/invoices_v1 --seed 7

eval:             ## replay the dataset through the pipeline; writes evals/reports/latest.*
	python -m evals.run

eval-gate:        ## same, but fail on any release-gate or baseline regression (used by CI)
	python -m evals.run --gate

LLM_MODEL ?= docflow-llm
eval-llm:         ## evaluate the AI agent on a local Ollama model (LLM_MODEL=...) against the offline extractor
	python -m evals.run --out evals/reports/offline
	DOCFLOW_OPENAI_BASE_URL=$${DOCFLOW_OPENAI_BASE_URL:-http://127.0.0.1:11434/v1} DOCFLOW_LLM_TIMEOUT_S=300 \
	DOCFLOW_LLM_MAX_RETRIES=1 DOCFLOW_CIRCUIT_BREAKER_FAILURES=1000 \
	python -m evals.run --chain "openai:$(LLM_MODEL),heuristic" --out evals/reports/llm
	python -m evals.compare evals/reports/offline evals/reports/llm --labels "Offline extractor" "$(LLM_MODEL)" \
	  --out evals/reports/comparison.md

demo:             ## seed vendors/POs and process 60 sample invoices so the UI has data
	python -m docflow.cli demo --limit 60

build-ui:
	cd frontend && npm run build

migrate:
	alembic upgrade head

docker-up:
	docker compose up --build

deploy-hf:        ## publish the public demo to a Hugging Face Space (needs PRO; after `hf auth login`)
	python deploy/huggingface/deploy.py $(if $(SPACE),--space $(SPACE))

space-bundle:     ## build the Hugging Face Space folder without uploading (deploy/huggingface/build)
	python deploy/huggingface/deploy.py --dry-run --out deploy/huggingface/build

clean:
	rm -rf data .pytest_cache .ruff_cache .coverage frontend/dist
