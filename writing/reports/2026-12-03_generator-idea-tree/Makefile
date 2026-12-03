ROOT := $(abspath ../../..)
PYTHON := $(ROOT)/.venv/bin/python
# Frozen copy of the R2 ledger + fit summary the page was written from; only
# `make snapshot` reads it, everything else uses the versioned snapshot.json.

.PHONY: all prepare snapshot
all: index.html

index.html: index.qmd styles.scss tree.js assets/status.md
	quarto render index.qmd --to html

assets/status.md: snapshot.json prepare.py
	$(PYTHON) prepare.py

prepare: assets/status.md

snapshot:
	@test -n "$(FROZEN)" || { echo 'Specify FROZEN=directory containing progress.json and summary.json' >&2; exit 2; }
	$(PYTHON) prepare.py --frozen $(FROZEN)
