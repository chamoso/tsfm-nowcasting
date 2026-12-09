setup:
	bash scripts/setup_env.sh

.PHONY: latex-tables posthoc phase2-prepare phase2-run phase2-eval phase2-us oecd-download oecd-prepare oecd-run oecd-eval setup combine switch components hybrid scarcity data data-nyfed select-dfm select-dfm-intl data-intl backtest backtest-intl ablation ablation-revisions finetune finetune-panel eval tables check test clean

PYTHON ?= .venv311/bin/python
RUN = $(PYTHON) -m src.experiments.run_backtest

data:
	$(RUN) --config configs/data.yaml --stage download

select-dfm:
	$(RUN) --config configs/experiment_us.yaml --stage select-dfm

select-dfm-intl:
	$(RUN) --config configs/experiment_intl.yaml --stage select-dfm

data-nyfed:
	$(PYTHON) -c "import logging; logging.basicConfig(level=logging.INFO); from src.data.nyfed import download_staff_nowcast; download_staff_nowcast()"

data-intl:
	$(RUN) --config configs/data_intl.yaml --stage download

FAMILIES ?= econ,ml,tsfm

backtest:
	$(RUN) --config configs/experiment_us.yaml --stage backtest --families $(FAMILIES)

backtest-intl:
	$(RUN) --config configs/experiment_intl.yaml --stage backtest

ablation:
	$(RUN) --config configs/experiment_us.yaml --stage backtest \
		--ablation balanced_panel --families econ,ml,tsfm

ablation-revisions:
	$(RUN) --config configs/experiment_us.yaml --stage backtest \
		--ablation final_vintage --families econ,ml,tsfm

finetune:
	$(RUN) --config configs/experiment_us.yaml --stage finetune

finetune-panel:
	$(RUN) --config configs/experiment_us.yaml --stage finetune-panel

combine:
	$(RUN) --config configs/experiment_us.yaml --stage combine

switch:
	$(RUN) --config configs/experiment_us.yaml --stage switch

components:
	$(RUN) --config configs/experiment_us.yaml --stage components

hybrid:
	$(RUN) --config configs/experiment_us.yaml --stage hybrid

scarcity:
	$(RUN) --config configs/experiment_scarcity_w20.yaml --stage backtest --families econ,ml,tsfm
	$(RUN) --config configs/experiment_scarcity_w40.yaml --stage backtest --families econ,ml,tsfm

eval:
	$(RUN) --config configs/experiment_us.yaml --stage evaluate

tables:
	$(RUN) --config configs/experiment_us.yaml --stage tables

all: data data-nyfed select-dfm backtest finetune finetune-panel ablation ablation-revisions \
	data-intl select-dfm-intl backtest-intl combine switch components hybrid scarcity eval tables

test:
	$(PYTHON) -m pytest -q

check:
	$(PYTHON) -m black --check src tests && $(PYTHON) -m ruff check src tests

format:
	$(PYTHON) -m black src tests && $(PYTHON) -m ruff check --fix src tests

clean:
	rm -rf results/preds results/eval results/tables results/figures results/*/manifest.json

oecd-download:
	$(PYTHON) -c "from src.data import oecd_rtdb; import yaml; c = yaml.safe_load(open('configs/oecd/confirmation.yaml')); [oecd_rtdb.download_country(x, ['PRVM','TOVM','UNEMP','CP','EX','IM','EMP','LI_AA']) for x in c['candidates']]"

oecd-prepare:
	$(PYTHON) -m src.experiments.oecd_confirmation prepare

oecd-run:
	for c in $$(ls configs/oecd/data_*.yaml | sed 's/.*data_//; s/.yaml//'); do bash scripts/oecd_country.sh $$c; done

oecd-eval:
	$(PYTHON) -m src.experiments.oecd_confirmation evaluate

phase2-prepare:
	$(PYTHON) -m src.experiments.phase2 prepare

phase2-run:
	$(PYTHON) scripts/phase2_run.py 3

phase2-eval:
	$(PYTHON) -m src.experiments.phase2 evaluate
	PYTHONPATH=. $(PYTHON) -m src.experiments.figure_dose

posthoc:
	for f in configs/oecd/posthoc/experiment_*.yaml; do $(RUN) --config $$f --stage backtest --families fill; done
	PYTHONPATH=. $(PYTHON) -m src.experiments.posthoc_review

phase2-us:
	for r in expanding w20 w40; do $(RUN) --config configs/phase2_us/experiment_us_$$r.yaml --stage backtest --families econ,fill; done
	PYTHONPATH=. $(PYTHON) -m src.experiments.phase2_us

latex-tables:
	$(PYTHON) scripts/build_tables.py
