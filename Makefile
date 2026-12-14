.PHONY: all test lint format typecheck prep audit tables figures clean

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
BLACK ?= .venv/bin/black
MYPY ?= .venv/bin/mypy

all: test lint

test:
	$(PYTEST) tests -v

lint:
	$(RUFF) check src tests
	$(BLACK) --check src tests

format:
	$(RUFF) check --fix src tests
	$(BLACK) src tests

typecheck:
	$(MYPY) src tests

prep:
	@echo "Running data preparation sanity checks..."
	$(PYTHON) -c "import nesyv; print('nesyv ready for data prep')"

audit:
	@echo "Running E0 audit script..."
	$(PYTHON) scripts/e0_audit.py

tables:
	@echo "Generating paper tables from results/..."
	$(PYTHON) scripts/make_tables.py

figures:
	@echo "Generating paper figures from results/..."
	$(PYTHON) scripts/make_figures.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
