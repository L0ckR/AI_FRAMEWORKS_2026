PYTHON ?= python

.PHONY: requirements data labs
requirements:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) -m ai_labs.dataset

labs:
	$(PYTHON) -m ai_labs.run
