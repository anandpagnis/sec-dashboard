# One command for every check: lint, then all tests (no network or API keys needed).
.PHONY: check lint test fix

check: lint test

lint:
	ruff check

test:
	python -m pytest -q

fix:
	ruff check --fix
