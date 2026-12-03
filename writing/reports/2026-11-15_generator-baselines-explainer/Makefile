ROOT := ../../..
PYTHON := $(ROOT)/.venv/bin/python
FROZEN := $(ROOT)/results/noise_generator_paper/neural_extension_evidence.json
FROZEN_CONTROL := $(ROOT)/results/noise_generator_paper/neural_extension/control_combined
EVIDENCE := $(ROOT)/results/noise_generator_paper/active/neural_extension_evidence.json
BRAVE := $(shell command -v brave)

.PHONY: all prepare refresh-provenance
all: prepare
	QUARTO_CHROMIUM="$(BRAVE)" quarto render index.qmd --to html

prepare: $(EVIDENCE)
	MPLBACKEND=Agg $(PYTHON) prepare.py

refresh-provenance: $(EVIDENCE)
	MPLBACKEND=Agg $(PYTHON) prepare.py --provenance-only

$(EVIDENCE): $(FROZEN) $(FROZEN_CONTROL)/control_probe.json $(FROZEN_CONTROL)/control_measurements.npz $(ROOT)/src/experiments/generator_paper/neural_analysis.py
	cd $(ROOT) && PYTHONPATH=src .venv/bin/python -m experiments.generator_paper.neural_analysis
