# Makefile: caly projekt jedna komenda (make all). Przed uzyciem aktywuj srodowisko wirtualne i zainstaluj pakiety (make setup).
#
# Domyslnie make uzywa config/config_reproduce.yaml: wyniki trafiaja do reports_reproduction/ i models_reproduction/,
# a oficjalne wyniki w repozytorium (reports/, models/, blokada testu) zostaja nietkniete.
# Praca na oficjalnych katalogach: make CONFIG=config/config.yaml <cel>

PYTHON ?= python
CONFIG ?= config/config_reproduce.yaml
SMOKE  ?= config/config_smoke.yaml

.PHONY: help all setup prepare data features tune select train evaluate evaluate-official monitor compare analysis test smoke api app docker clean clean-data
.NOTPARALLEL:

help:
	@echo Najwazniejsze cele:
	@echo   make setup            instalacja pakietow z requirements.txt
	@echo   make all              odtworzenie wynikow od zera: dane, cechy, modele, ocena, monitoring, porownanie, testy
	@echo   make smoke            szybki test srodowiska na 3 miesiacach danych
	@echo   make data             pobranie danych Citi Bike i pogody
	@echo   make features         cechy z przeszlosci
	@echo   make tune             strojenie hiperparametrow, dlugie: uzywa zapisanego logu prob
	@echo   make select           dopasowanie najlepszych konfiguracji i wybor modelu na walidacji
	@echo   make train            model koncowy na train i valid
	@echo   make evaluate         ocena na tescie w katalogu odtworzenia, bezpieczna do powtarzania
	@echo   make compare          porownanie z wynikami w repozytorium
	@echo   make monitor          monitoring dryfu cech i jakosci
	@echo   make analysis         stacking, koszt decyzji, SHAP, przedzialy ufnosci, dlugie
	@echo   make test             testy pytest
	@echo   make api              API: http://127.0.0.1:8000/docs
	@echo   make app              demo Streamlit
	@echo   make docker           obraz Dockera citibike-api
	@echo   make clean            sprzatanie plikow generowanych

all: prepare data features select train evaluate monitor compare test

setup:
	$(PYTHON) -m pip install -r requirements.txt

prepare:
	$(PYTHON) -m src.reproduce prepare --config $(CONFIG)

data:
	$(PYTHON) -m src.prepare_data --config $(CONFIG)
	$(PYTHON) -m src.external --config $(CONFIG)

features:
	$(PYTHON) -m src.features --config $(CONFIG)

tune:
	$(PYTHON) -m src.tune --config $(CONFIG)

select:
	$(PYTHON) -m src.select_model --config $(CONFIG)

train:
	$(PYTHON) -m src.train --config $(CONFIG)

evaluate:
	$(PYTHON) -m src.evaluate --config $(CONFIG)

# JEDNORAZOWA oficjalna ocena na tescie (juz wykonana, blokada w reports/test_evaluation_lock.json)
evaluate-official:
	$(PYTHON) -m src.evaluate --config config/config.yaml

monitor:
	$(PYTHON) -m src.monitoring --config $(CONFIG)

compare:
	$(PYTHON) -m src.reproduce compare --config $(CONFIG)

analysis:
	$(PYTHON) -m src.stacking --config $(CONFIG)
	$(PYTHON) -m src.decision --config $(CONFIG)
	$(PYTHON) -m src.explain --config $(CONFIG)
	$(PYTHON) -m src.uncertainty --config $(CONFIG)

test:
	$(PYTHON) -m pytest

smoke:
	$(PYTHON) -m src.prepare_data --config $(SMOKE)
	$(PYTHON) -m src.external --config $(SMOKE)
	$(PYTHON) -m src.features --config $(SMOKE)
	$(PYTHON) -m src.baselines --config $(SMOKE)

api:
	$(PYTHON) -m uvicorn api.app:app

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

docker:
	docker build -t citibike-api .

clean:
	$(PYTHON) scripts/clean.py

clean-data:
	$(PYTHON) scripts/clean.py --data