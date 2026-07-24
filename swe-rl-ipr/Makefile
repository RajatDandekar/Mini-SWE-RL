# swe-rl-ipr — developer tasks.
#
# The reward core (ipr/ + localgym + demo + tests) is stdlib-only, so `make test`
# and `make demo` run with no GPU, Docker, or network. The cloud stack (Modal /
# vLLM / torch / datasets) lives behind the `run`, `cloud`, and `train` extras and
# is only pulled when you ask for it. `make install` installs the `dev` extra
# (ruff + mypy + pytest) for local iteration.

PYTHON ?= python3
VENV   ?= .venv
BIN    := $(VENV)/bin

.DEFAULT_GOAL := help

.PHONY: help venv install lint fmt typecheck test demo run clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

venv:  ## Create the local virtualenv
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip

install:  ## Editable install with dev extras (ruff, mypy, pytest)
	$(BIN)/python -m pip install -e '.[dev]'

lint:  ## Ruff lint the whole tree
	$(BIN)/ruff check .

fmt:  ## Ruff-format the whole tree
	$(BIN)/ruff format .

typecheck:  ## Mypy the ipr package (advisory — research code)
	$(BIN)/mypy ipr

test:  ## Run the test suite
	$(BIN)/pytest -q

demo:  ## The magic-moment table (cheat caught, real fix kept)
	$(BIN)/ipr demo

run:  ## Full offline pipeline (ingest + demo + train + gap + report)
	$(BIN)/ipr run-all

clean:  ## Remove caches, build artifacts, and generated reports
	rm -rf build dist *.egg-info .mypy_cache .ruff_cache .pytest_cache .cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
