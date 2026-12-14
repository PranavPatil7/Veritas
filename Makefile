.PHONY: test verify lint

test:
	pytest

verify:
	guardian-truth inspect-data
	guardian-truth verify

lint:
	ruff check src tests
