PY ?= python
.PHONY: data check test
data:
	$(PY) -m qualitune.cli stage=data
check:
	ruff check . && ruff format --check . && mypy
test:
	pytest -n 4
