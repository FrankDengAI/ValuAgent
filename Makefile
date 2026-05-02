.PHONY: install test lint format clean train-smoke seed-artifacts export-bundle mcp

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[dev]"

seed-artifacts:
	$(PYTHON) scripts/seed_artifacts.py

export-bundle:
	$(PYTHON) scripts/export_serving_bundle.py --config configs/experiment/smoke.yaml

mcp:
	$(PYTHON) -m valuagent.mcp

test:
	$(PYTHON) -m pytest tests/ -q --tb=short

lint:
	$(PYTHON) -m ruff check valuagent scripts tests

format:
	$(PYTHON) -m ruff format valuagent scripts tests

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache htmlcov

train-smoke:
	$(PYTHON) scripts/train.py --config configs/experiment/smoke.yaml
