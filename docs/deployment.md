# Deployment

Three images, one shared `data/` tree (`raw → shards+lineage → checkpoints`):

| Image | Dockerfile | Runs |
|---|---|---|
| `llm-data-pipeline-dashboard:1.4.0` | `llm-data-pipeline/Dockerfile` | Streamlit dashboard (long-running service) |
| `llm-data-pipeline:1.4.0` | `llm-data-pipeline/Dockerfile.pipeline` | Spark batch/stream job + synthetic producer (`MODE=batch\|stream\|producer`, JDK 17 + PySpark 3.5.1) |
| `llm-data-pipeline-train:1.4.0` | `llm-data-pipeline/Dockerfile.train` | `training.train_ddp` (CPU torch by default) |

All images: pinned base (`python:3.12-slim`), non-root user, no `:latest`.
Data is **not** baked into images — mount a volume/PVC at the data root.

## 1. Docker Compose (local / single host)

```bash
cd llm-data-pipeline
cp .env.example .env   # optional tweaks

# Kafka for true streaming (localhost-only ports):
docker compose up -d kafka zookeeper

# Produce synthetic raw docs (no broker -> file fallback in data/raw/):
docker compose --profile pipeline run --rm \
  -e MODE=producer -e PRODUCE_COUNT=3000 pipeline

# Batch pipeline -> data/shards/*.parquet + *.lineage.json + metrics:
docker compose --profile pipeline run --rm pipeline
# Streaming instead (needs the broker above + topic, see README):
docker compose --profile pipeline run --rm \
  -e MODE=stream -e STREAM_DURATION=120 pipeline

# Train (CPU smoke by default):
docker compose --profile train run --rm train --steps 200 --batch-size 8

# Dashboard on http://127.0.0.1:8501 :
docker compose --profile dashboard up -d dashboard
```

## 2. Kubernetes (`deploy/k8s/`)

Manifests: namespace, ConfigMap (non-secret env), RWX PVC, dashboard
Deployment+Service (probes, resources, non-root), pipeline Job + 6-hour
CronJob, hourly producer CronJob, ad-hoc training Job, and an example
Ingress (excluded from kustomization until you set host/TLS/auth).

```bash
# 1. Build & push the three images to YOUR registry (never :latest):
docker build -t registry.example.com/llm-data-pipeline-dashboard:1.4.0 llm-data-pipeline
docker build -t registry.example.com/llm-data-pipeline:1.4.0 -f llm-data-pipeline/Dockerfile.pipeline llm-data-pipeline
docker build -t registry.example.com/llm-data-pipeline-train:1.4.0 -f llm-data-pipeline/Dockerfile.train llm-data-pipeline
docker push registry.example.com/llm-data-pipeline-dashboard:1.4.0 \
             registry.example.com/llm-data-pipeline:1.4.0 \
             registry.example.com/llm-data-pipeline-train:1.4.0
#    (or point the kustomization `images:` transformers at your registry)

# 2. Adjust deploy/k8s/storage.yaml storageClassName to an RWX class,
#    and configmap.yaml (Kafka hosts, thresholds) if needed.

# 3. Apply:
kubectl apply -k deploy/k8s/

# 4. Seed data, run the pipeline once, then train:
kubectl -n llm-pipeline create job --from=cronjob/producer-schedule seed-1
kubectl -n llm-pipeline create job --from=cronjob/pipeline-batch-schedule batch-1
kubectl -n llm-pipeline logs -f deploy/dashboard

# 5. Dashboard: port-forward for a quick look, or apply ingress.yaml
#    after setting a real host + TLS + authentication in front of it
#    (Streamlit has no built-in auth -- docs/owasp-checklist.md A01):
kubectl -n llm-pipeline port-forward svc/dashboard 8501:8501
```

GPU training: rebuild `Dockerfile.train` with the CUDA wheel matching your
driver (`pip install torch --index-url https://download.pytorch.org/whl/cu124`
or current equivalent), push as a new tag, and uncomment the
`nvidia.com/gpu` limit in `deploy/k8s/train-job.yaml`. Multi-process DDP
(`torchrun`) needs a `torchrun` entrypoint override — the shipped image is
the single-process path on purpose.

## Configuration & secrets

- Env only (`config.load_config`): `PIPELINE_ROOT`, `KAFKA_*`, thresholds.
  In compose/k8s `PIPELINE_ROOT` points at the mounted data volume root.
- No secrets are required by design. If your Kafka/Airflow/dashboard needs
  credentials, inject them via your platform's secret store — never bake
  them into images or commit them (see SECURITY.md).

## Rollback

Images are immutable by tag: redeploy the previous `1.3.x`-equivalent tag
(or rebuild from the previous commit) and re-apply. On-disk data is
forward-compatible (see runbook "Rollback").

## Not covered here

Airflow itself is deployed with the official Airflow Helm chart / Docker
image separately — point its DAG folder at `airflow_dags/llm_pretraining_dag.py`
and set `PIPELINE_ROOT` to the same data volume. Validation status: manifests
are schema-checked by `tests/test_deployment_files.py` in CI and Dockerfiles
are built in CI; no live cluster run was performed for 1.4.0 (see AUDIT.md).

## 3. Hosting platforms & shared storage

See **[hosting.md](hosting.md)** for the full platform comparison
(one-VM Compose, managed k8s, PaaS jobs) and step-by-step shared-storage
walkthroughs (S3/GCS/R2/B2/MinIO buckets mounted at `PIPELINE_ROOT`,
verified with `scripts/check_storage_mount.py`).

## 4. Streamlit & similar PaaS hosting (dashboard ONLY)

The **dashboard** is a plain Streamlit app — it deploys anywhere Streamlit
runs. The **pipeline, producer and training jobs do not**: Streamlit
Community Cloud and friends are frontend hosts with ephemeral filesystems,
no Spark/Kafka/GPU, and no long-running background jobs. Those stay on
Compose/k8s/a VM (sections 1–2). The often-confusing part: the dashboard
reads `data/metrics/*.jsonl` + `data/shards/*.lineage.json` from local disk,
so on a stateless host it starts empty until you sync those files/dirs in
(copy them in, mount a volume, or deploy a shared data dir — production
multi-host setups should put metrics/lineage on object storage and point
`PIPELINE_ROOT` there).

| Platform | How | Notes |
|---|---|---|
| **Streamlit Community Cloud** | share.streamlit.io → New app → this repo, branch `production-grade-upgrade` (or `main` after merge), **Main file path:** `llm-data-pipeline/dashboard/app.py`, Python 3.12 | The builder auto-installs the **repo-root** `requirements.txt` (dashboard-only: streamlit+pandas — added for exactly this), applies `.streamlit/config.toml`, supports private repos for your connected account. Set env/secret `DASHBOARD_AUTO_REFRESH=0` (Advanced settings/secrets) so it doesn't rerun every 5s. No persistent disk: metrics uploads won't survive redeploys |
| **Hugging Face Spaces** | Create a Space with Docker SDK and this `Dockerfile` (or push image to your namespace) | Spaces give the container the app port via their proxy; persistent storage is anpaid add-on — same data caveat |
| **Render / Fly.io / Railway** | Web service from `llm-data-pipeline/Dockerfile` | Honours the injected `$PORT` (CMD + healthcheck are PORT-aware) and `/healthz`; mount a persistent disk at `/app/data` if you want metrics to survive restarts. Terminate TLS/auth at the platform edge — Streamlit has none built in |
| **Posit Connect** | Publish the app directory (`dashboard/` + `config.py`) as a Streamlit app | Enterprise/internal hosting; same local-files caveat |

Suggested production shape: **pipeline + training on k8s/VM writing metrics
and lineage to shared storage; dashboard alone on Streamlit Cloud/PaaS
pointed at that storage** (`PIPELINE_ROOT`/`METRICS_DIR` via `config.py`
env vars). Do not try to run `spark-submit` inside a Streamlit app process.
