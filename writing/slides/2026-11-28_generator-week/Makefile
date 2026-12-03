QUARTO ?= quarto
PYTHON ?= python3
BUN ?= bun
LOCK = flock /tmp/stcmp-doc-build.lock systemd-run --user --scope -q -p MemoryMax=2G -p CPUQuota=100%

.PHONY: all html serve pdf handout
all: html

# Private photos and flight previews must already be staged. Do not distribute the media tree.
html:
	$(LOCK) sh -ec '$(PYTHON) prepare.py stationary; $(PYTHON) prepare.py listening; $(QUARTO) render slides.qmd --to revealjs'

serve:
	$(PYTHON) -u ../../reports/2026-11-28_stationary-generator-comparison/serve.py --slides

# Print default views through the running presentation server and a private Brave CDP endpoint.
pdf:
	$(LOCK) $(BUN) print.mjs "$(CDP)"

# Only this waveform-free edition is eligible for the portable handoff.
handout:
	$(LOCK) $(QUARTO) render handout.qmd --to revealjs
	$(LOCK) $(BUN) print.mjs "$(CDP)" handout
