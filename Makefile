# Reproduction workflow for HW-SSDCL.
# Each target is idempotent and skips work whose outputs already exist.

PYTHON ?= python
COHORTS ?= darwin pds77 newhandpd

.PHONY: all data features splits main ablations transfer sensitivity \
        mechanism explain stats tables figures verify smoke test lint clean

all: data features splits main ablations transfer sensitivity \
     mechanism explain stats tables figures verify

data:
	bash scripts/00_download_data.sh

features:
	$(PYTHON) scripts/01_extract_characteristics.py --cohort pds77
	$(PYTHON) scripts/01_extract_characteristics.py --cohort newhandpd

splits:
	$(PYTHON) scripts/02_make_splits.py --cohorts $(COHORTS)

main:
	bash scripts/11_run_all_methods.sh

ablations:
	$(PYTHON) scripts/20_run_ablations.py

transfer:
	$(PYTHON) scripts/30_run_transfer.py --controls --label-fractions 0.10 0.25 0.50 1.00

sensitivity:
	$(PYTHON) scripts/40_run_sensitivity.py

mechanism:
	$(PYTHON) scripts/50_mechanism_checks.py
	$(PYTHON) scripts/51_direction_retention.py

explain:
	$(PYTHON) scripts/60_explanations.py
	$(PYTHON) scripts/61_graph_aware_perturbation.py

stats:
	$(PYTHON) scripts/70_statistical_tests.py

tables:
	$(PYTHON) scripts/80_make_tables.py --tables 1 2 3 4 5 6

figures:
	$(PYTHON) scripts/81_make_figures.py --figures 2 3 4 5 6 7

verify:
	$(PYTHON) scripts/90_verify_reproduction.py

smoke:
	$(PYTHON) scripts/10_run_nested_cv.py --method hw_ssdcl --cohort darwin --repeats 1

test:
	pytest -q

lint:
	ruff check src tests scripts

clean:
	rm -rf results/logs/*.log
	find . -type d -name "__pycache__" -exec rm -rf {} + || true
	find . -type f -name "*.pyc" -delete
