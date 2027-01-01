.PHONY: install test lint run docker
install:
	pip install -e ".[dev]"
test:
	pytest -q
lint:
	ruff check src tests
run:
	press-rip run
docker:
	docker build -t press-rip . && docker run --rm -v $$(pwd)/results:/app/results -v $$(pwd)/data:/app/data press-rip
