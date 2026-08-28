.DEFAULT_GOAL := help
VENV := .venv
PY   := $(VENV)/bin/python

.PHONY: help install run test lint fmt docker clean

help: ## Show this help
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## Create the venv and install dependencies
	uv venv $(VENV)
	VIRTUAL_ENV=$(VENV) uv pip install -e ".[dev]"

run: ## Start the runtime and console on http://localhost:8000
	$(VENV)/bin/uvicorn agentkit.api:app --reload --port 8000

test: ## Run the suite (offline, no API key)
	$(PY) -m pytest -q

lint: ## Lint with ruff
	$(VENV)/bin/ruff check agentkit tests

fmt: ## Auto-fix lint issues
	$(VENV)/bin/ruff check --fix agentkit tests

docker: ## Build and run in Docker
	docker build -t agentkit . && docker run --rm -p 8000:8000 agentkit

clean: ## Remove caches
	rm -rf .pytest_cache .ruff_cache **/__pycache__ data/sales.db
