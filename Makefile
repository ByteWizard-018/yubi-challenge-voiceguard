IMAGE ?= voiceguard:1.0.0
N ?= 100000
INPUT ?= data/sample/sample_calls.jsonl
DOCKER_RUN = docker run --rm -v "$(CURDIR)/reports:/app/reports"

.PHONY: run test audit bench local local-test clean

## One command: build the image and run end-to-end (100k calls) -> reports/
run:
	mkdir -p reports
	docker build -t $(IMAGE) .
	$(DOCKER_RUN) $(IMAGE) run --n $(N)

## Invariant + unit + adversarial test suite inside the container
test:
	docker build -t $(IMAGE) .
	docker run --rm --entrypoint python $(IMAGE) -m pytest -q tests

## Audit your own JSONL file (out-of-sample data): make audit INPUT=path/to/calls.jsonl
audit:
	mkdir -p reports
	docker build -t $(IMAGE) .
	docker run --rm -v "$(CURDIR)/reports:/app/reports" -v "$(abspath $(INPUT)):/app/input.jsonl:ro" \
		$(IMAGE) audit --input /app/input.jsonl --out reports/audit

## Throughput scaling (workers x ML cache on/off)
bench:
	mkdir -p reports
	docker build -t $(IMAGE) .
	$(DOCKER_RUN) $(IMAGE) bench --n $(N) --workers-list 1,2,4

## Without Docker (Python 3.12, pinned deps)
local:
	PYTHONPATH=src python -m voiceguard run --n $(N)

local-test:
	PYTHONPATH=src python -m pytest -q tests

clean:
	rm -rf reports/* data/eval_stream.jsonl .pytest_cache .hypothesis
