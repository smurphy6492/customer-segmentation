PYTHON ?= python

.PHONY: install lint type-check test check clean download run report

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check . --fix && $(PYTHON) -m ruff format .

type-check:
	$(PYTHON) -m mypy src/

test:
	$(PYTHON) -m pytest

check: lint type-check test

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

download:
	$(PYTHON) scripts/download_data.py

run:
	$(PYTHON) scripts/run_analysis.py

report: run
	@echo "Report generated at output/report.html"
