.PHONY: help install install-all test test-cov lint format typecheck ci \
        benchmark serve clean paper

PYTHON ?= python

help:
	@echo "Common targets:"
	@echo "  make install       - editable install, core + dev extras"
	@echo "  make install-all   - editable install, all extras (dense/sparse/api/analysis/dev)"
	@echo "  make test          - run unit tests"
	@echo "  make test-cov      - run unit tests with coverage report"
	@echo "  make lint          - ruff check"
	@echo "  make format        - ruff format (auto-fix)"
	@echo "  make typecheck     - mypy --strict on src/"
	@echo "  make ci            - lint + typecheck + test (mirrors GitHub Actions)"
	@echo "  make benchmark     - run the README quick-start demo benchmark"
	@echo "  make serve         - run the FastAPI server locally"
	@echo "  make paper         - build paper/main.pdf"
	@echo "  make clean         - remove caches, build artifacts, __pycache__"

install:
	$(PYTHON) -m pip install -e ".[dev]"

install-all:
	$(PYTHON) -m pip install -e ".[all]"

test:
	pytest tests/unit -q

test-cov:
	pytest tests/unit -q --cov=retrieval_benchmark --cov-report=term-missing

lint:
	ruff check .

format:
	ruff format .
	ruff check --fix .

typecheck:
	mypy src

ci: lint typecheck test

benchmark:
	$(PYTHON) scripts/run_benchmark.py \
		--dataset synthetic-scifact \
		--retrievers bm25 dense hybrid \
		--corpus-sizes 50 100 \
		--top-k 10 \
		--output artifacts/reports/demo

serve:
	uvicorn retrieval_benchmark.api.app:app --reload --port 8000

paper:
	cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.py[co]" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	rm -rf build dist src/*.egg-info
	rm -rf artifacts reports
