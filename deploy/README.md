# Deployment & Container Environments

This directory organizes the deployment workflows and container runtime assets for the **NHL-Analytics (Rinklytics)** platform.

---

## Directory Architecture

```
deploy/
├── README.md                  # Deployment overview & environments guide
├── huggingface/
│   └── bootstrap_dataset.py   # Builds the dashboard's local Parquet tables (staging_data/); no upload
└── local/                     # Local testing container environment (Port 1901)
    ├── Dockerfile             # Multi-layer build running Streamlit on port 1901
    ├── .dockerignore          # Excludes large raw data and dev caches
    ├── requirements.txt       # Pinned container runtime dependencies
    ├── docker-compose.yml     # Single-command container orchestration
    └── README.md              # Step-by-step local build and execution guide
```

---

## 1. Dashboard tables

[`deploy/huggingface/bootstrap_dataset.py`](huggingface/bootstrap_dataset.py) builds the dashboard's Parquet
tables from `latest/` into `deploy/huggingface/staging_data/` (gitignored). `run_local.ps1` runs it and points
the app at the folder with `RINKLYTICS_DATA_DIR`. Without that variable the app reads the public upstream
dataset ([`jjerlee/nhl-analytics`](https://huggingface.co/datasets/jjerlee/nhl-analytics)), read-only.

```bash
python deploy/huggingface/bootstrap_dataset.py
```

Uploading to Hugging Face (Space deploys, dataset syncs, the nightly recap agent) was removed in December 2026:
the workflows, `sync_dataset.py`, `spaces_rinklytics.py` and every `sync_to_huggingface` call are gone.

---

## 2. Local Container Testing: Docker Environment (Port 1901)

To test the application locally inside an isolated container identical to production:

* **Directory:** [`deploy/local/`](local/)
* **Port:** **`1901`** (`http://localhost:1901`)
* **Quick Run:**
  ```bash
  docker build -t rinklytics:local -f deploy/local/Dockerfile .
  docker run -d --name rinklytics-local -p 1901:1901 rinklytics:local
  ```
  Or via Docker Compose:
  ```bash
  docker compose -f deploy/local/docker-compose.yml up -d --build
  ```
