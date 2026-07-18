# ⚡ Energy Price Forecasting — Kubernetes Deployment

A Kubernetes deployment layer for [`energy-price-forecasting-mlops`](https://github.com/kcodes01/energy-price-forecasting-mlops) — takes the FastAPI serving layer from that repo and runs it as a containerized workload on a local Kubernetes cluster (Docker Desktop), wired up to the same ClickHouse, MLflow, and MinIO infrastructure the parent project uses locally.

This repo answers one question: **can the MLOps serving API run reliably inside Kubernetes, not just as a bare `uvicorn` process?** Getting there required tracing and fixing five separate connectivity/dependency issues between the containerized app and its external dependencies — documented in full below, since the debugging path is arguably the most useful part of this repo.

> Parent project: [energy-price-forecasting-mlops](https://github.com/kcodes01/energy-price-forecasting-mlops) — model training, MLflow tracking, and the FastAPI serving logic all live there. This repo only adds the Kubernetes deployment layer around it.

---

## 🛠️ Tech stack

| Layer | Tool | Role |
|---|---|---|
| Container orchestration | Kubernetes (Docker Desktop) | Runs the API as a Deployment + Service |
| Containerization | Docker | Packages the FastAPI app |
| API framework | FastAPI + Uvicorn | Serves predictions, model info, health, metrics |
| Feature store | ClickHouse | Read-only source of model input features |
| Experiment tracking | MLflow (tracking server + model registry) | Model versioning, metrics, promotion |
| Artifact storage | MinIO (S3-compatible) | Stores trained model files (`model.pkl`, etc.) |
| Model | LightGBM (point estimate + 2 quantile models) | Price prediction with calibrated confidence interval |
| Monitoring | Prometheus-format `/metrics` endpoint | Request counts, latencies, error rates |

**Why this split matters:** ClickHouse, MLflow, and MinIO all run as regular Docker containers directly on the host machine (outside the Kubernetes cluster). The Kubernetes pod is a separate, isolated network namespace — none of these dependencies are reachable via `localhost` from inside the pod. Every fix in this project comes back to that one fact.

---

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                      Docker Desktop (macOS host)                │
│                                                                  │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐         │
│  │  ClickHouse  │   │    MLflow    │   │    MinIO     │         │
│  │  :8123       │   │  :5000       │   │  :9000/9001  │         │
│  │  (Docker)    │   │ (venv proc.) │   │  (Docker)    │         │
│  └──────┬───────┘   └──────┬───────┘   └──────┬───────┘         │
│         │                  │                  │                 │
│         │     host.docker.internal (all three reachable)        │
│         │                  │                  │                 │
│  ┌──────┴──────────────────┴──────────────────┴───────┐         │
│  │        Docker Desktop Kubernetes (kind-style)        │         │
│  │  ┌─────────────────────────────────────────────┐    │         │
│  │  │  Pod: energy-price-api                        │    │         │
│  │  │  image: energy-price-api:v5                    │    │         │
│  │  │  ┌───────────────────────────────────────┐     │    │         │
│  │  │  │ FastAPI (uvicorn, port 8000)            │     │    │         │
│  │  │  │  /health  /docs  /metrics               │     │    │         │
│  │  │  │  /model/info  /predict/price            │     │    │         │
│  │  │  └───────────────────────────────────────┘     │    │         │
│  │  │  resources: requests 100m/256Mi, limits 500m/512Mi│  │         │
│  │  └─────────────────────────────────────────────┘    │         │
│  │                       │                               │         │
│  │  Service: energy-price-api-service (NodePort 32312)  │         │
│  └────────────────────────┬──────────────────────────────┘        │
│                            │ kubectl port-forward 8000:8000        │
└────────────────────────────┴────────────────────────────────────┘
                              │
                        curl / browser
                     http://localhost:8000
```

---

## 📋 Deployment flow

1. **Build** the FastAPI app into a Docker image (`Dockerfile` → `energy-price-api:vN`)
2. **Deploy** via `kubernetes/deployment.yaml` (Deployment) and `kubernetes/service.yaml` (NodePort Service)
3. **Wire up connectivity** from the pod to host-machine services (ClickHouse, MLflow, MinIO) via `host.docker.internal`
4. **Verify** end-to-end: pod health → API routes → real predictions backed by real data and a real model artifact

---

## 🐛 The debugging journey — five real bugs

Deploying the container was the easy part; making `/predict/price` actually return a real prediction (instead of a 500) surfaced five distinct, unrelated problems. Documenting them here because each one is a common gotcha for anyone containerizing an app that depends on host-machine services.

### 1. ClickHouse unreachable — `localhost` means the pod, not the host

**Symptom:** `/predict/price` returned `500`; logs showed:
```
OperationalError: HTTPConnectionPool(host='localhost', port=8123): ... Connection refused
```
**Cause:** The app defaulted to `CLICKHOUSE_HOST=localhost`. Inside a container, `localhost` refers to the container itself — not the Docker host running ClickHouse.

**Fix:** Point the pod at the host machine instead:
```bash
kubectl set env deployment/energy-price-api \
  CLICKHOUSE_HOST=host.docker.internal \
  CLICKHOUSE_PORT=8123
```

### 2. MLflow tracking URI unreachable — DNS name with no matching Service

**Symptom:** Logs showed a fallback warning:
```
NameResolutionError("... Failed to resolve 'mlflow' ...")
```
**Cause:** The app defaulted to `http://mlflow:5000` — a Kubernetes-style short DNS name with no matching Service in the cluster, since MLflow runs as a bare process on the host, not in-cluster.

**Fix:** Same pattern as ClickHouse:
```bash
kubectl set env deployment/energy-price-api \
  MLFLOW_TRACKING_URI=http://host.docker.internal:5000
```

### 3. MLflow artifact storage on local disk — invisible to the container

**Symptom:** `/predict/price` still 500'd even after tracking connectivity was fixed:
```
OSError: No such file or directory: '/Users/.../mlruns/1/.../artifacts/model/.'
```
**Cause:** MLflow's tracking metadata (over HTTP) worked fine — but the model *artifact* was stored on local disk (`--default-artifact-root ./mlruns`), an absolute Mac filesystem path with no meaning inside the container.

**Two options considered:**
- `hostPath` volume mount — tried first, but failed distinctively: Docker Desktop's Kubernetes created empty placeholder directories instead of actually bind-mounting the real folder contents (confirmed via `docker run -v` working fine while `kubectl` mounts came up empty). Abandoned as unreliable for this environment.
- **MinIO as an S3-compatible artifact store** — the fix that worked, since it only requires network access (already proven reliable via `host.docker.internal`), not filesystem sharing.

**Fix:** Created a new MLflow experiment with `s3://mlflow-artifacts/` as its artifact root (existing experiments keep their artifact location fixed at creation time — restarting the server doesn't retroactively migrate them), retrained a fresh model version into MinIO, and promoted it:
```bash
mlflow server --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root s3://mlflow-artifacts/ \
  --host 0.0.0.0 --port 5000

python scripts/train.py               # logs new version to the MinIO-backed experiment
python scripts/promote_model.py --version <N>
```

### 4. Missing `boto3` — the app image never needed S3 before

**Symptom:**
```
ModuleNotFoundError: No module named 'boto3'
```
**Cause:** `boto3` is required by MLflow to talk to any S3-compatible store, but the app never had a dependency on it until artifacts moved to MinIO.

**Fix:** Added to `requirements.txt`, rebuilt the image:
```bash
echo "boto3" >> requirements.txt
docker build -t energy-price-api:v4 .
```

### 5. Missing `libgomp1` — LightGBM's native library needs an OS-level dependency

**Symptom:**
```
OSError: libgomp.so.1: cannot open shared object file: No such file or directory
```
**Cause:** `python:3.12-slim` doesn't include GNU OpenMP runtime libraries, which LightGBM's compiled backend needs to load. This never surfaced earlier because every previous request failed *before* reaching the model-loading step.

**Fix:** Added to the `Dockerfile`:
```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
```
Rebuilt as `energy-price-api:v5` — this was the final fix. `/predict/price` returned a real prediction immediately after.

---

## ✅ Final verified result

```bash
$ curl -X POST http://localhost:8000/predict/price -H "Content-Type: application/json" -d '{}'
{
  "timestamp": "2026-07-18T00:44:45.812394Z",
  "predicted_price_eur_mwh": 137.02,
  "confidence_interval": [98.0, 169.6],
  "model_version": "10",
  "features_used": {
    "residual_load_mwh": 43933.14,
    "renewable_pct": 25.05,
    "total_renewable_mwh": 14682.12,
    "hour_of_day": 5,
    "price_lag_24h": 172.76
  }
}
```

Real ClickHouse features → real LightGBM model (v10) loaded from MinIO → real calibrated prediction, served entirely from inside Kubernetes.

### Health check summary

| Endpoint | Result |
|---|---|
| `GET /health` | ✅ `200`, fast |
| `GET /docs` | ✅ Swagger UI renders |
| `GET /openapi.json` | ✅ Full route list |
| `GET /metrics` | ✅ Prometheus format, real counters |
| `GET /model/info` | ✅ Real MLflow metadata (v10, LightGBM, RMSE 38.6, R² 0.71) |
| `POST /predict/price` | ✅ Real prediction with calibrated interval |

### Cluster state

```
NAME                                READY   STATUS    RESTARTS   AGE
energy-price-api-755d7d6cfb-47lwc   1/1     Running   0          —

NAME                       TYPE       CLUSTER-IP     PORT(S)
energy-price-api-service   NodePort   10.96.181.66   8000:32312/TCP
```

---

## ⚡ Quick start

Prerequisite: the [energy-price-forecasting-mlops](https://github.com/kcodes01/energy-price-forecasting-mlops) stack running locally — ClickHouse, MLflow (pointed at a MinIO artifact root), and MinIO itself, all as Docker/local processes on the host.

```bash
# 1. Build the image
docker build -t energy-price-api:v5 .

# 2. Deploy to Kubernetes (Docker Desktop's built-in cluster)
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml

# 3. Point the pod at host-machine dependencies
kubectl set env deployment/energy-price-api \
  CLICKHOUSE_HOST=host.docker.internal \
  CLICKHOUSE_PORT=8123 \
  MLFLOW_TRACKING_URI=http://host.docker.internal:5000 \
  MLFLOW_S3_ENDPOINT_URL=http://host.docker.internal:9000 \
  AWS_ACCESS_KEY_ID=minioadmin \
  AWS_SECRET_ACCESS_KEY=minioadmin

# 4. Verify rollout
kubectl rollout status deployment/energy-price-api
kubectl get pods

# 5. Access the API
kubectl port-forward svc/energy-price-api-service 8000:8000
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict/price -H "Content-Type: application/json" -d '{}'
```

---

## 📁 Project structure

```
Dockerfile                  Base image + libgomp1 system dependency
requirements.txt            Python deps, including boto3 (for MinIO/S3 artifact access)
kubernetes/
├── deployment.yaml          Deployment spec (env vars, resource limits)
└── service.yaml             NodePort Service (8000 → 32312)
app/                         FastAPI app (from the parent repo)
monitoring/                  Prometheus-related config
```

---

## ⚠️ Known limitations / next steps

- **Local-only setup**: `host.docker.internal` assumes Docker Desktop's Kubernetes on macOS. Doesn't generalize to `kind`, `minikube`, or a real multi-node cluster without rethinking service discovery (e.g. running ClickHouse/MLflow/MinIO *inside* the cluster instead).
- **No liveness/readiness probes configured** — `/health` exists and works but isn't wired into the Deployment spec yet, so Kubernetes can't yet detect and restart a hung pod automatically.
- **No explicit timeouts on outbound calls** — during debugging, failed ClickHouse/MLflow calls were observed hanging 60–125 seconds before returning a 500, rather than failing fast. Worth adding explicit `timeout=` values to those HTTP/DB clients.
- **NodePort not directly reachable on `localhost`** — works via `kubectl port-forward` only; NodePort access on Docker Desktop needs further investigation if that convenience matters for future demos.
- Everything else about the model itself (accuracy, data-quality history, calibration methodology) is documented in the [parent repo's README](https://github.com/kcodes01/energy-price-forecasting-mlops) — this repo is purely about the deployment layer.

---

## 👤 Author

Kaleab Ejigayehu Teka — Data Engineer & Analytics Engineer, Berlin

Parent project: [energy-price-forecasting-mlops](https://github.com/kcodes01/energy-price-forecasting-mlops)
