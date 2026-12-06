SHELL := /bin/bash

.PHONY: install assets train lint test build serve notebooks demo
install:
	source .venv/bin/activate && python -m pip install -e '.[dev]'
	npm --prefix frontend ci
assets:
	source .venv/bin/activate && python -m driveforesight.assets --depth
train:
	source .venv/bin/activate && python -m driveforesight.forecast --device cpu
lint:
	source .venv/bin/activate && ruff check .
test:
	source .venv/bin/activate && pytest -q
	npm --prefix frontend test
build:
	npm --prefix frontend run build
serve: build
	source .venv/bin/activate && python -m uvicorn driveforesight.api:app --host 127.0.0.1 --ws-max-size 2097152
notebooks:
	source .venv/bin/activate && python scripts/execute_notebooks.py
demo:
	source .venv/bin/activate && python -m driveforesight.demo data/raw/street.webm
