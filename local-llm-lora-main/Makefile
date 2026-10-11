SHELL := /usr/bin/env bash
PY    := python

.PHONY: help install install-dev lint format typecheck test test-fast cov clean build docs

help:
	@echo "Targets:"
	@echo "  install       install runtime deps"
	@echo "  install-dev   install runtime + dev deps + pre-commit hooks"
	@echo "  lint          ruff + black --check"
	@echo "  format        black + ruff --fix"
	@echo "  typecheck     mypy --strict"
	@echo "  test          pytest"
	@echo "  test-fast     pytest -x -q --no-cov"
	@echo "  cov           pytest --cov --cov-report=term-missing"
	@echo "  build         python -m build"
	@echo "  clean         remove build / cache artefacts"

install:
	$(PY) -m pip install -r requirements.txt

install-dev:
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt
	$(PY) -m pip install -e .
	$(PY) -m pre_commit install

lint:
	$(PY) -m ruff check src tests
	$(PY) -m black --check --line-length=100 src tests

format:
	$(PY) -m black --line-length=100 src tests
	$(PY) -m ruff check --fix src tests
	$(PY) -m ruff format src tests

typecheck:
	$(PY) -m mypy --strict src

test:
	$(PY) -m pytest

test-fast:
	$(PY) -m pytest -x -q --no-cov

cov:
	$(PY) -m pytest --cov=local_llm_lora --cov-report=term-missing

build:
	$(PY) -m build

clean:
	rm -rf build dist .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage \
	       src/*.egg-info **/*.egg-info

docs:
	@echo "Open docs/ARCHITECTURE.md"