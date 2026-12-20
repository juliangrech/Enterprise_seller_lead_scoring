.PHONY: install lint test validate gate ci freeze compare

install:
	python -m pip install -r requirements.txt
	python -m pip install --no-deps -e .

lint:
	ruff check --select E9,F src tests

test:
	python -m pytest -q

validate:
	python -m lead_scoring.evaluate validate

gate:
	python -m lead_scoring.evaluate gate

freeze:
	python -m lead_scoring.evaluate freeze

compare:
	python -m lead_scoring.evaluate compare

ci: lint test validate gate
