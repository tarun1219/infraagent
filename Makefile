.PHONY: reproduce test install paper
PYTHON ?= python3

reproduce:
	PYTHON=$(PYTHON) sh scripts/reproduce_paper.sh

test:
	$(PYTHON) -m pytest -q

variants:
	$(PYTHON) scripts/variant_audit.py

install:
	$(PYTHON) -m pip install -r requirements.txt

paper:
	$(PYTHON) scripts/build_papers.py
