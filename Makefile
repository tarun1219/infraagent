.PHONY: reproduce test install paper
PYTHON ?= python3

reproduce:
	PYTHON=$(PYTHON) sh scripts/reproduce_paper.sh

test:
	$(PYTHON) -m pytest -q

install:
	$(PYTHON) -m pip install -r requirements.txt

paper:
	tectonic paper/audit.tex
