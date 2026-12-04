# Local Docker Deployment Guide (Port 1901)

This directory contains the Docker configuration to build, run, and test the **Rinklytics (NHL Analytics)** dashboard locally in an isolated container on port **1901**.

---

## 🚀 Quick Start

### Option A: Using Docker CLI

Run these commands from the **repository root directory**:

1. **Build the image:**
   ```bash
   docker build -t rinklytics:local -f deploy/local/Dockerfile .
   ```

2. **Run the container (binding port 1901):**
   ```bash
   docker run -d --name rinklytics-local -p 1901:1901 rinklytics:local
   ```

3. **Verify in browser:**
   Open your browser and navigate to:
   👉 **[http://localhost:1901](http://localhost:1901)**

---

### Option B: Using Docker Compose (Recommended)

From the repository root directory (rebuilds and cleans up old untagged images & excess build cache):
```bash
docker compose -f deploy/local/docker-compose.yml up -d --build && docker image prune -f && docker builder prune -f --reserved-space=2GB
```

To stop:
```bash
docker compose -f deploy/local/docker-compose.yml down
```

---

## 🧹 Disk Hygiene & Cache Cleanup

Always pair local rebuilds with image and BuildKit cache pruning to avoid multi-gigabyte storage growth:

* **Standard post-build cleanup** (removes replaced `<none>` images and caps BuildKit cache at 2 GB while keeping `pip install` cached for fast rebuilds):
  ```bash
  docker image prune -f && docker builder prune -f --reserved-space=2GB
  ```

* **Full deep clean** (reclaims all BuildKit cache and dangling images):
  ```bash
  docker image prune -f && docker builder prune -af
  ```

* **Check Docker disk usage:**
  ```bash
  docker system df
  ```

---

## 🛠 Container Management & Debugging

* **View live logs:**
  ```bash
  docker logs -f rinklytics-local
  ```

* **Check container health:**
  ```bash
  docker ps -f name=rinklytics-local
  ```

* **Stop the container:**
  ```bash
  docker stop rinklytics-local
  ```

* **Remove the container:**
  ```bash
  docker rm rinklytics-local
  ```

* **Rebuild after making code changes (with cleanup):**
  ```bash
  docker compose -f deploy/local/docker-compose.yml up -d --build && docker image prune -f && docker builder prune -f --reserved-space=2GB
  ```

---

## ⚙️ Architecture & Configuration Notes

* **Port Mapping (`1901:1901`):** The container configures Streamlit to listen natively on port `1901` (`--server.port=1901`) with external binding (`--server.address=0.0.0.0`).
* **Lean Runtime Image (~1.0 GB):** Uses `python:3.13-slim` with prebuilt Python wheels (no `build-essential` or `curl` installed; healthcheck uses Python's `urllib.request`).
* **Optimized Layer Caching:** `requirements.txt` is cached before lightweight source code layers (`app/` last), so code edits rebuild in seconds without invalidating dependency layers.
* **Excluded Data Context & Read-Only Bind Mounts:** Large analytical datasets (`latest/`, `app/data/hit_eda/`, `dev/decision_science/`, `dev/player/`, `dev/player_team_success/`) along with `.git/` and `.venv/` are excluded via `deploy/local/Dockerfile.dockerignore` (keeping build context ~2 MB) and bind-mounted read-only (`:ro`) by `deploy/local/docker-compose.yml`. When running standalone without Compose, `app/exe/data_loader.py` falls back to Hugging Face Datasets and GitHub raw URLs.
