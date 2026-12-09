.PHONY: install build-ui dev serve test lint eval eval-real check-model dataset

install:          ## Python package with dev tools, and the UI's packages
	pip install -e ".[dev]"
	cd frontend && npm ci

build-ui:         ## build the web UI that the API serves
	cd frontend && npm run build

serve:            ## API + web UI on http://localhost:8000
	python -m docflow serve

dev:              ## UI with hot reload on :5173 (run `make serve` alongside)
	cd frontend && npm run dev

check-model:      ## is the model server up, and can it read a small invoice?
	python -m docflow check-model

test:             ## backend and UI tests
	pytest --cov=docflow
	cd frontend && npm test

lint:
	ruff check docflow evals tests

eval:             ## accuracy on the labelled dataset with the configured model (LIMIT=n for a subset)
	python -m evals.run $(if $(LIMIT),--limit $(LIMIT),) --progress

REAL_SETS ?= swipe_gst nephrocare_real kaggle_synthetic

eval-real:        ## accuracy on the real/outside datasets in data/datasets (REAL_SETS="a b" to choose)
	@for set in $(REAL_SETS); do \
		if [ -f data/datasets/$$set/labels.jsonl ]; then \
			echo "== $$set"; python -m evals.run --dataset data/datasets/$$set --out evals/reports/$$set --progress || exit 1; \
		else echo "skipping $$set: data/datasets/$$set/labels.jsonl not found"; fi; \
	done

dataset:          ## regenerate the synthetic labelled dataset
	python -m evals.generate_dataset --out evals/datasets/invoices_v1 --seed 7
