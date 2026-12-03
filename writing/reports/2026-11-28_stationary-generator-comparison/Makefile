BOUND := flock /tmp/stcmp-doc-build.lock systemd-run --user --scope --quiet -p MemoryMax=2G -p CPUQuota=100%

.PHONY: all serve
all:
	$(BOUND) sh -ec 'python3 prepare.py && quarto render index.qmd --to html'

serve:
	python3 serve.py
