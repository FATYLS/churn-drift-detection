# Détection de drift et monitoring — Churn Telco

Travaux pratiques Session 5 : détection de drift (PSI, KS) et monitoring d'une API de prédiction de churn.

## Fichiers

- `S5_TP1_drift_detection.ipynb` — PSI, KS test, simulation de drift
- `S5_TP2_monitoring_api.ipynb` — monitoring API (métriques, drift-check)
- `S5_churn_api_extended/` — API FastAPI
- `data/` — données pour le TP1

## Installation

```bash
cd S5_churn_api_extended
pip install -r requirements.txt
```

## Tests

```bash
cd S5_churn_api_extended
pytest -v
```

## API

```bash
cd S5_churn_api_extended
uvicorn app.main:app --reload
```

Endpoints : `/predict`, `/metrics`, `/drift-check`
