.PHONY: install generate validate train test clean

install:
	python -m pip install -e ".[dev]"

generate:
	python -m risk_pipeline.cli generate --rows 6000 --seed 42

validate:
	python -m risk_pipeline.cli validate --input data/raw/synthetic_applications.csv

train:
	python scripts/run_pipeline.py

test:
	python -m pytest

clean:
	rm -f outputs/reports/new_recommendations.csv
