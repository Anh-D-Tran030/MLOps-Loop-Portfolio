# MLOps Loop

[![CI](https://github.com/Anh-D-Tran030/MLOps-Loop-Portfolio/actions/workflows/ci.yml/badge.svg)](https://github.com/Anh-D-Tran030/MLOps-Loop-Portfolio/actions/workflows/ci.yml)

A personal demo of an ML release loop, built on public Kaggle sales data: serve a forecast, check for drift, retrain, and release a new model only after a person approves it. It runs as a local demo.

## Status

**Works**

- A LightGBM sales forecast served through FastAPI, with latency metrics for Prometheus and a Grafana dashboard.
- Training with a chronological train/validation split, tracked in MLflow.
- A drift check using the population stability index (PSI). Above the threshold, a workflow trains a candidate model, registers it as `Staging` and opens an issue.
- Promotion by a manually started workflow, which tags a release and builds the image. I ran the full loop, from retraining to a released image, in August 2026.

**Known limits**

- The drift check raises false alarms. It reported the same PSI (0.8703) day after day because its reference data doesn't match the data it is compared with. The comparison window is sampled from the training dataset, not from live traffic.
- The scheduled retraining job started failing in late September 2026. GitHub Actions currently lists the workflow as disabled due to inactivity.
- The LLM evaluation gate scores a fixed sample of 15 examples. It isn't connected to a live RAG system.

**Next**

1. Rebuild the drift reference data.
2. Find out why the retraining job fails, and fix it.

## How it fits together

```
Kaggle data → train → MLflow (Staging) → manual approval → MLflow (Production) → image on GHCR
                ↑
          drift check (PSI above 0.2)
```

"Production" is the MLflow registry stage used by the release workflow.

| Part | Built with |
|---|---|
| Forecast API | FastAPI, LightGBM, Pydantic, Docker |
| Drift check and metrics | Evidently, Prometheus, Grafana |
| Model tracking and registry | MLflow |
| LLM evaluation check | DeBERTa NLI, Sentence Transformers, token overlap |
| Automation | GitHub Actions |

## Run it

Docker Compose starts the published API image with Prometheus, Grafana and MLflow.

```bash
git clone https://github.com/Anh-D-Tran030/MLOps-Loop-Portfolio.git
cd MLOps-Loop-Portfolio

docker compose up
```

| Service | URL |
|---|---|
| Forecast API | http://localhost:8000/docs |
| Grafana | http://localhost:3000 (local login: admin / admin) |
| Prometheus | http://localhost:9090 |
| MLflow | http://localhost:5000 |

## Train a local model

Use Python 3.11 and save the [Kaggle Store Sales data](https://www.kaggle.com/c/store-sales-time-series-forecasting/data) to `data/train.csv`. From the repository root:

```bash
pip install -r services/forecast-api/training/requirements.txt
python services/forecast-api/training/train.py
cp model.pkl services/forecast-api/model.pkl
docker build -t mlops-loop:local services/forecast-api
docker run --rm -p 8000:8000 mlops-loop:local
```

Stop the Compose stack first if it is already using port 8000.

## CI

The CI workflow runs lint, API tests and the LLM evaluation check on pull requests, pushes to `main` and release tags matching `v*`. The image publish job runs on those release tags.

## Author

Anh Duc Tran, Bachelor of Artificial Intelligence student at UTS · [GitHub](https://github.com/Anh-D-Tran030)
