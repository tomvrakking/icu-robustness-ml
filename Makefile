# Shortcuts for the common commands (each prints what it runs). `make help` lists them.
PYTHON ?= python
DEMO   := data/raw/mimiciv-demo/2.2

.PHONY: help install test demo-data demo figures jed

help:
	@echo "make install    install the repo and its test tools (pip install -r requirements.txt)"
	@echo "make test       run the tests (invented data, about 1 min)"
	@echo "make demo-data  download the open MIMIC-IV demo (100 patients, ~15 MB) to $(DEMO)"
	@echo "make demo       whole pipeline on the demo: build, train, robustness, figures"
	@echo "make jed        full run on the EPFL Jed cluster (see docs/cluster.md)"

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -q

demo-data:
	$(PYTHON) -m src.data.get_demo --dest $(DEMO)

demo: demo-data
	$(PYTHON) -m src.run_all --mimic-dir $(DEMO) --name demo --profile demo
	$(PYTHON) -m src.evaluation.robustness --data data/processed/demo --results data/results/demo \
		--bootstrap 50
	$(PYTHON) -m src.visualization.results --data data/processed/demo --results data/results/demo

jed:
	bash slurm/full_run.sh
