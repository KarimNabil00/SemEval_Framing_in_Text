# Thin wrappers around scripts/. Set EXP / RUN on the command line.
#
#   make audit
#   make build
#   make train EXP=e1_tfidf
#   make submission RUN=runs/20261202-211945_e1_tfidf
#
# ST1_DATA_ROOT must point at the release root for audit/build.

PYTHON ?= python
EXP ?= e1_tfidf
RUN ?=
PARTICIPANT ?= $(ST1_DATA_ROOT)/3_dev-set-nov-release/EN/subtask-1-participant.txt
RAW_DIR ?= $(ST1_DATA_ROOT)/3_dev-set-nov-release/EN/raw-documents

.PHONY: help audit build train predict score submission test lint clean

help:
	@echo "audit       inspect the corpus"
	@echo "build       build data/processed parquet files"
	@echo "train       train EXP=$(EXP)"
	@echo "predict     predict dev with RUN=<run dir>"
	@echo "score       score a prediction (GOLD=... PRED=...)"
	@echo "submission  build submissions/<exp>.zip from RUN=<run dir>"
	@echo "test        run the unit tests"
	@echo "lint        ruff check + format check"

audit:
	$(PYTHON) scripts/01_audit_data.py

build:
	$(PYTHON) scripts/02_build_dataset.py

train:
	$(PYTHON) scripts/03_train.py --exp $(EXP)

predict:
	@test -n "$(RUN)" || (echo "Set RUN=<run dir>" && exit 1)
	$(PYTHON) scripts/04_predict.py --run $(RUN) \
		--participant "$(PARTICIPANT)" --raw-dir "$(RAW_DIR)" \
		--out submissions/$(EXP).tsv

score:
	@test -n "$(GOLD)" || (echo "Set GOLD=<gold file>" && exit 1)
	@test -n "$(PRED)" || (echo "Set PRED=<prediction tsv>" && exit 1)
	$(PYTHON) scripts/05_score.py --gold "$(GOLD)" --pred "$(PRED)" \
		--out-dir results/$(EXP)

submission:
	@test -n "$(RUN)" || (echo "Set RUN=<run dir>" && exit 1)
	$(PYTHON) scripts/06_make_submission.py --run $(RUN) \
		--participant "$(PARTICIPANT)" --raw-dir "$(RAW_DIR)" \
		--out submissions/$(EXP).zip

test:
	$(PYTHON) -m pytest -q

lint:
	ruff check src scripts tests

clean:
	rm -rf runs/*.tmp .pytest_cache .ruff_cache
