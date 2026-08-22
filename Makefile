# Content Recommendation Engine
# Uniform verbs across the portfolio: setup · data · train · evaluate · test · lint

PYTHON      ?= python
VENV        ?= .venv
BIN         := $(VENV)/bin
CONFIG      ?= config/default.yaml
export PYTHONPATH := src

.DEFAULT_GOAL := help
.PHONY: help setup data train frontier evaluate gate-c test lint format clean

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

setup:  ## Create the virtual environment and install dependencies
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt

data:  ## Verify the interaction log loads and report density
	$(BIN)/python -c "from recommendation_engine.config import load_config; from recommendation_engine.data import load_interactions; load_interactions(load_config())"

train:  ## Fit and score every arm on the validation split
	$(BIN)/python -m recommendation_engine.train --config $(CONFIG)

frontier:  ## Sweep the alpha accuracy/discovery frontier
	$(BIN)/python -m recommendation_engine.frontier --config $(CONFIG)

evaluate: train  ## Alias for train on the validation split

gate-c:  ## Open the SEALED temporal split. Readiness review only.
	$(BIN)/python -m recommendation_engine.train --config $(CONFIG) --open-sealed-split

test:  ## Run the unit tests
	$(BIN)/pytest -q

lint:  ## Lint and format check
	$(BIN)/ruff check src tests
	$(BIN)/black --check src tests

format:  ## Apply formatting
	$(BIN)/black src tests
	$(BIN)/ruff check --fix src tests

clean:  ## Remove build, cache, and artefact directories
	rm -rf .pytest_cache .ruff_cache .mypy_cache **/__pycache__
