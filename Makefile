.PHONY: install build-ui dev serve test lint eval check-model dataset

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

dataset:          ## regenerate the synthetic labelled dataset
	python -m evals.generate_dataset --out evals/datasets/invoices_v1 --seed 7
