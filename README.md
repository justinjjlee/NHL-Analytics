<h1>
<a href="https://rinklytics.substack.com/">
<img src="app/assets/img_main.jpeg" width="80px" align="left" style="margin-right: 15px;" alt="nhla-logo"> 
</a> Rinklytics: Sports Data Analytics & Public Lakehouse
</h1>

[![justinjjlee - NHL-Analytics](https://img.shields.io/static/v1?label=justinjjlee&message=NHL-Analytics&color=blue&logo=github)](https://github.com/justinjjlee/NHL-Analytics "Go to GitHub repo")
[![stars - NHL-Analytics](https://img.shields.io/github/stars/justinjjlee/NHL-Analytics?style=social)](https://github.com/justinjjlee/NHL-Analytics)
[![forks - NHL-Analytics](https://img.shields.io/github/forks/justinjjlee/NHL-Analytics?style=social)](https://github.com/justinjjlee/NHL-Analytics)
[![Substack - Rinklytics](https://img.shields.io/badge/Substack-Read-FF6719?logo=substack&logoColor=white)](https://rinklytics.substack.com/)
[![Hugging Face - Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-yellow)](https://huggingface.co/spaces/jjerlee/rinklytics)
[![Hugging Face - Datasets](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Datasets-blue)](https://huggingface.co/datasets/jjerlee/nhl-analytics)

**NHL Analytics (Rinklytics)** is an end-to-end sports analytics platform and public open-data lakehouse. It collects, cleans, models, and visualizes National Hockey League (NHL) data, uncovering tactical behaviors, physical momentum, market odds efficiencies, and player career trajectories.

All deep-dive articles and analytical methodologies are published on **[Substack (rinklytics.substack.com)](https://rinklytics.substack.com/)**.

---

## 🏛️ System Scope & Architecture

The platform operates across four coordinated environments:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        NHL API & Data Sources                          │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │ Daily Automated Pulls (09:00 & 20:00 UTC)
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   GitHub Actions Automation & CI/CD                    │
│   • Scrapes raw box scores, odds, player logs, and play-by-play events │
│   • Commits incremental updates to latest/ repository files            │
│   • Deduplicates & synchronizes typed Parquet panels to Hugging Face   │
└──────────────────┬──────────────────────────────────┬──────────────────┘
                   │                                  │
                   ▼                                  ▼
┌──────────────────────────────────────┐  ┌──────────────────────────────┐
│  🤗 Hugging Face Public Datasets     │  │  ☁️ Databricks & Cloud Lake  │
│  (jjerlee/nhl-analytics)             │  │  • Large-scale out-of-core   │
│  • 14 seasons (2013–present)         │  │    data engineering (DuckDB) │
│  • Snappy-compressed Parquet tables  │  │  • Continuous-time SSM       │
│  • Games, Odds, Plays, Hits, Players │  │    Kalman Filter estimation  │
└──────────────────┬───────────────────┘  └──────────────────────────────┘
                   │
                   ▼ Fast Parquet Streaming
┌────────────────────────────────────────────────────────────────────────┐
│                     Rinklytics Web Application                         │
│   • Live Space: https://huggingface.co/spaces/jjerlee/rinklytics       │
│   • Local Testing Container: Docker on port 1901 (localhost:1901)      │
│   • Visualizes Game Scores, Betting Odds, Hit Momentum, & Shot Maps    │
└────────────────────────────────────────────────────────────────────────┘
```

### Core Components

| Domain | Platform / Endpoint | Description |
| :--- | :--- | :--- |
| **Interactive Dashboard** | [**Hugging Face Spaces (`jjerlee/rinklytics`)**](https://huggingface.co/spaces/jjerlee/rinklytics) | Live Streamlit application streaming longitudinal data directly from Hugging Face Parquet tables with zero cold-start database overhead. |
| **Public Data Lakehouse** | [**Hugging Face Datasets (`jjerlee/nhl-analytics`)**](https://huggingface.co/datasets/jjerlee/nhl-analytics) | Clean, typed multi-season panel datasets (2013–2026+) covering game box scores, US/CAN closing betting odds, player game appearances, play-by-play events, and physical hit sequences. |
| **Big Data Engineering** | **Databricks Workspaces** | Distributed compute and ML pipelines for processing multi-million play-by-play sequences, training PyTorch state-space models, and out-of-core analytics via DuckDB. |
| **Pipeline Automation** | **GitHub Actions Workflows** | Daily automated cron jobs that harvest NHL API endpoints, commit data to GitHub, and trigger atomic Parquet syncs to Hugging Face. |

---

## 🛠️ Technology Stack

| Layer | Tools & Technologies |
| :--- | :--- |
| **Languages** | Python 3.13, Julia |
| **Cloud & Deployment** | Databricks, Hugging Face Spaces & Datasets, GitHub Actions, Docker |
| **Data Engine & Storage** | DuckDB, Pandas, PyArrow, Parquet (Snappy), Unity Catalog |
| **Machine Learning & Modeling** | PyTorch (State-Space Models & Kalman Filtering), SciPy, Scikit-learn |
| **Visualization & App** | Streamlit, Plotly Express & Graph Objects, Folium, Matplotlib, Seaborn |

---

## 🚀 Running Locally

The dashboard runs out of the box using the pre-compiled datasets included in [`latest/`](latest/) or streamed directly from [Hugging Face Datasets](https://huggingface.co/datasets/jjerlee/nhl-analytics).

### Option A: Native Execution
```bash
# Install dependencies
uv pip install -r src/requirements/requirements.txt

# Run the Streamlit app
uv run streamlit run app/app.py
```
Access the application at 👉 **`http://localhost:8501`**

### Option B: Isolated Docker Container (Port 1901)
```bash
# Build and run container
docker build -t rinklytics:local -f deploy/local/Dockerfile .
docker run -d --name rinklytics-local -p 1901:1901 rinklytics:local
```
Access the container at 👉 **`http://localhost:1901`**  
*(See [**`deploy/local/README.md`**](deploy/local/README.md) for full Docker and Docker Compose instructions).*

---

## 📚 Documentation & Deep-Dive Guides

For in-depth specifications, architectural details, and research notebooks, refer to the dedicated guides:

| Guide / Resource | Description |
| :--- | :--- |
| [**`deploy/README.md`**](deploy/README.md) | Overview of deployment environments and container architecture. |
| [**`deploy/huggingface/README.md`**](deploy/huggingface/README.md) | Complete guide to Hugging Face Spaces & Datasets synchronization engines and CI/CD triggers. |
| [**`deploy/huggingface/huggingface_dataset.md`**](deploy/huggingface/huggingface_dataset.md) | Official Dataset Card, column dictionaries, schemas, and PyArrow/Polars loading examples. |
| [**`deploy/local/README.md`**](deploy/local/README.md) | Docker & Docker Compose setup for local container testing on port 1901. |
| [**`dev/decision_science/impact_of_hits/`**](dev/decision_science/impact_of_hits/) | Continuous-time State-Space Model and Kalman filter modeling the momentum effect of physical hits. |
| [**`dev/player/player_draft/`**](dev/player/player_draft/) | Amateur draft lifecycle analysis, survival modeling, and NCAA prospect progression. |
| [**`dev/team_success/`**](dev/team_success/) | Pythagorean expectation, Corsi/Fenwick metrics, and Elo rating betting efficiency. |

---

<details>
<summary><strong><em>Development & Local Setup</em></strong></summary>

### Project Structure
This repository integrates both analytics workflows and a predictive betting model:

```
NHL-Analytics/
├── app/                      # Streamlit web application
├── packages/nhl_model/       # NHL betting model (merged from separate repo)
│   └── nhl_model/
│       ├── src/              # Core model code (API clients, features, training)
│       ├── scripts/          # Prediction and training scripts
│       └── tests/            # Test suite for model
├── src/                      # Main analytics & data processing code
├── latest/                   # Cached game/team/betting data
├── requirements.txt          # Unified dependencies (all projects)
└── README.md
```

### Quick Start (Development)
1. **Clone and set up environment:**
   ```bash
   git clone https://github.com/justinjjlee/NHL-Analytics.git
   cd NHL-Analytics
   python -m venv .venv
   source .venv/bin/activate  # or .\.venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```

2. **Run tests (nhl_model):**
   ```bash
   pytest packages/nhl_model/nhl_model/tests/ -v
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app/app.py
   ```

4. **Use the prediction model:**
   ```bash
   python packages/nhl_model/nhl_model/scripts/predict_tomorrow.py
   ```

### Dependencies
All project dependencies are consolidated in [requirements.txt](requirements.txt). This includes:
- **Core:** numpy, pandas, scipy, scikit-learn
- **Model:** xgboost, joblib
- **Visualization:** matplotlib, seaborn, plotly, folium, dash
- **Web/API:** requests, flask, streamlit
- **Data:** duckdb, xarray, h5py
- **Utilities:** pyyaml, tqdm, python-dateutil, pytz

### Module Imports
After the merge, model code lives under `packages.nhl_model.nhl_model.src`:
```python
# In tests and scripts
from packages.nhl_model.nhl_model.src import nhl_api, nhl_stats, boxscore, data, features
```

### History & Integration
The nhl_model was merged into this repository on **2025-12-22** using `git subtree` to preserve full commit history. Both repositories share overlapping data sources and dependencies; this monorepo structure enables:
- Single unified environment
- Shared test infrastructure
- Simplified CI/CD workflow
- Easier cross-project refactoring

</details>

```
   ,
    -   \O                                     ,  .-.___
  -     /\                                   O/  /xx\XXX\
 -   __/\ `\                                 /\  |xx|XXX|
    `    \, \_ =                          _/` << |xx|XXX|
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
```
