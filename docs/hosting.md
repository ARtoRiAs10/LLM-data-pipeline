# Hosting the whole project + shared storage

## Short answer

- **Whole project** (pipeline + training + dashboard): host on **one VM**
  (cheapest, simplest), or on a **managed Kubernetes** cluster, or split:
  PaaS jobs for compute + object storage for data. Streamlit-only hosts
  (Streamlit Cloud, HF Spaces) can only run the **dashboard** — see
  [deployment.md §3](deployment.md).
- **Shared storage:** get an **S3-compatible object bucket** (AWS S3,
  Google Cloud Storage, Azure Blob, Cloudflare R2, Backblaze B2, or
  self-hosted MinIO) and **mount it as a folder** at `PIPELINE_ROOT`.
  The code only uses filesystem paths, so no code changes are needed —
  `scripts/check_storage_mount.py` verifies the mount before first use.

## Option A — one VM, everything together (recommended start, ~€5–15/mo)

One Linux host running Docker Compose: Kafka + pipeline + train +
dashboard all share the VM's disk (that *is* your shared storage).

| Provider | Where to get it | Notes |
|---|---|---|
| Hetzner Cloud | console.hetzner.com → Add Server → CX22/CPX21, Ubuntu 24.04 | Cheapest EU/US VM for this size; ~€4–9/mo. Add a Volume (20–100 GB) if you outgrow the boot disk |
| DigitalOcean | cloud.digitalocean.com → Create → Droplet | Simple billing; Volumes attachable |
| AWS Lightsail / EC2 | aws.amazon.com → Lightsail | If you already live in AWS |

```bash
ssh user@your-vm
git clone <your fork url> && cd LLM-data-pipeline/llm-data-pipeline
docker compose up -d kafka zookeeper
docker compose --profile pipeline run --rm -e MODE=producer -e PRODUCE_COUNT=3000 pipeline
docker compose --profile pipeline run --rm pipeline
docker compose --profile train run --rm train --steps 200
docker compose --profile dashboard up -d dashboard   # http://<vm-ip>:8501 (binds 127.0.0.1; use SSH tunnel or your reverse proxy/TLS)
python scripts/check_storage_mount.py   # sanity-check the data root first
```

Good for: personal/demo/small-team production. Limits: one host = one
failure domain; Kafka+Spark+training compete for the same RAM (a 2–4 vCPU /
8 GB VM runs the toy pipeline fine; raise `spark.driver.memory` in the
entrypoint env for bigger corpora).

## Option B — managed Kubernetes (when you outgrow one VM)

GKE (console.cloud.google.com), EKS (console.aws.amazon.com/eks), AKS
(portal.azure.com), DigitalOcean Kubernetes, or cheap **k3s on Hetzner**
(k3s.io). Deploy with `kubectl apply -k deploy/k8s/` (see deployment.md).
Kubernetes storage options for the shared PVC (`deploy/k8s/storage.yaml`
needs an RWX `storageClassName`):

| Backend | Get it | Mount as |
|---|---|---|
| Cloud file storage: Amazon EFS / Google Filestore / Azure Files | Your cloud console → create file share, note mount target/IP | Native PVC via CSI drivers — true POSIX, best compatibility |
| JuiceFS (on any S3-compatible bucket) | juicefs.com → `juicefs mount s3://bucket /mnt/data`; k8s: JuiceFS CSI driver | POSIX over object storage; our top pick if your cluster has no RWX class |
| Longhorn (in-cluster) | longhorn.io on your own k8s nodes | RWX-ish volumes from local disks; you operate it |
| Same-node local PV | — | Only if pipeline+train+dashboard pods are pinned to one node (`nodeSelector`); simplest demo path, not HA |

## Option C — PaaS compute + object storage mount (no servers)

Compute: Fly.io Machines / Render Jobs / Railway cron / GitHub Actions
scheduled workflows can run the pipeline & train images. Data: the bucket
below, mounted into the job. Fly/Render **volumes are per-app/per-machine
and cannot be shared** between your pipeline app and dashboard app — that's
exactly why the bucket-mount pattern exists.

## Shared storage: where to get a bucket (step by step)

Pick any S3-compatible store; create it **private**, note credentials with
**least-privilege access to that bucket only**:

1. **AWS S3** — aws.amazon.com → S3 → Create bucket (region near your
   compute, Block Public Access ON, SSE on) → IAM → create user/access key
   scoped to `arn:aws:s3:::your-bucket/*`. ~$0.023/GB-month.
   Mount: [Mountpoint for Amazon S3](https://github.com/awslabs/mountpoint-s3)
   (`mount-s3 your-bucket /mnt/data`) or JuiceFS/rclone below.
2. **Google Cloud Storage** — console.cloud.google.com → Storage →
   Create bucket (single region near compute, uniform access) → service
   account key with Storage Object Admin on that bucket. ~$0.02/GB-month.
   Mount: [Cloud Storage FUSE](https://cloud.google.com/storage/docs/cloud-storage-fuse)
   (`gcsfuse your-bucket /mnt/data`, or the GKE CSI driver `filestore.csi.storage.gke.io`-style ephemeral volumes).
3. **Cloudflare R2** — dash.cloudflare.com → R2 → Create bucket → Manage
   API tokens (Object Read & Write, that bucket). Generous free tier
   (10 GiB-months) and **zero egress fees** — attractive for dashboards.
   Mount via rclone/JuiceFS (S3 endpoint `https://<account>.r2.cloudflarestorage.com`).
4. **Backblaze B2** — backblaze.com → B2 Cloud Storage → bucket + app key.
   10 GB free; S3-compatible endpoint. Mount via rclone/JuiceFS.
5. **Self-hosted MinIO** — min.io (free community edition), run it on the
   same VM (Option A) or any host you control; you get S3 API + full data
   ownership, you operate disks/backups. Ideal for dev/air-gapped use.
6. **Azure Blob** — portal.azure.com → Storage account → Blob containers →
   access key/SAS. Mount with BlobFuse2 (or JuiceFS S3 gateway).

### Mount it (same commands pattern on every provider)

```bash
# rclone (works with S3/GCS/R2/B2/MinIO -- configure once with `rclone config`)
pip install rclone  # or your distro package; on the VM:
rclone mount llmdata:/your-bucket /mnt/llm-data \
  --vfs-cache-mode full --allow-other --daemon

# JuiceFS alternative (POSIX semantics closest to a real disk):
juicefs format s3://your-bucket llm-pipeline
juicefs mount s3://your-bucket /mnt/llm-data -d

# Point the project at it and verify (write/fsync/atomic-rename probe):
export PIPELINE_ROOT=/mnt/llm-data
python scripts/check_storage_mount.py
docker compose --profile pipeline run --rm -e PIPELINE_ROOT=/mnt/llm-data pipeline
```

> The pipeline writes shards atomically via same-directory rename and
> appends metrics JSONL — both work on fuse mounts (Mountpoint/GCSFUSE/
> rclone with `--vfs-cache-mode full`/JuiceFS). Object storage's weaker
> fsync/durability semantics are acceptable for metrics/shards here;
> don't use a mounted bucket as your *only* copy of irreplaceable data —
> keep raw inputs backed up or re-generatable.

### Cost ballpark

At this project's scale (tens of GB): object storage ≈ **$0–2/mo** on any
provider above; compute dominates (VM €5–15/mo, or a k3s node ~€10/mo,
training GPU only when you actually train — rent hourly, e.g. RunPod/Vast/
cloud spot GPUs, mount the same bucket there).


## DigitalOcean specifics (yes — it works well there)

Three DO products, in order of fit for this project:

### 1. Droplet + Docker Compose — recommended

Closest to Option A above; the droplet's disk is your shared storage.

1. [cloud.digitalocean.com](https://cloud.digitalocean.com) → **Create →
   Droplet** → Ubuntu 24.04 LTS, plan **Basic (regular) 2 vCPU / 4 GB minimum**
   (4 vCPU / 8 GB comfortable for Kafka+Spark+Streamlit together; storage
   80 GB+ if you'll keep many shards). Add your **SSH key**.
2. **Advanced options → User data**: paste
   [`deploy/digitalocean/user-data.sh`](../deploy/digitalocean/user-data.sh)
   (edit `REPO_URL`/`BRANCH` at its top first). It installs Docker, adds
   4 GB swap (small droplets OOM building images without it), clones,
   boots Kafka, produces sample data, runs the pipeline once, and starts
   the dashboard.
3. **Networking → cloud firewall**: allow **22 from your IP only**; do
   **not** open 8501 (the dashboard binds `127.0.0.1` by design). Reach it
   via `ssh -L 8501:127.0.0.1:8501 root@<droplet-ip>`, or put the example
   [`Caddyfile`](../deploy/digitalocean/Caddyfile.example) in front for
   HTTPS on 443.
4. Watch first-boot: `ssh root@<ip> journalctl -u cloud-final -f`.

Daily ops are plain Compose (`docker compose --profile pipeline run --rm pipeline`, etc. — see [deployment.md](deployment.md) §1). Attach a **DO Volume** (Marketplace → Volumes) and mount it at the app's `data/` path if you need more disk than the droplet SSD.

Shared storage on a droplet = a **Spaces** bucket mounted with rclone
(instead of/in addition to local disk), e.g. for backups or multi-droplet
sharing: cloud.digitalocean.com → **Spaces → Create Space** (region near
the droplet, e.g. `nyc3` → endpoint `https://nyc3.digitaloceanspaces.com`)
→ **API → Spaces Keys → Generate New Key** (save the secret once — it
won't be shown again), then on the droplet:

```bash
rclone config   # new remote: type s3, endpoint above, your Spaces key/secret
rclone mount myspaces:your-bucket /mnt/llm-data --vfs-cache-mode full --allow-other --daemon
PIPELINE_ROOT=/mnt/llm-data python3 scripts/check_storage_mount.py
```

### 2. DOKS (managed Kubernetes) — when you outgrow one droplet

cloud.digitalocean.com → **Create → Kubernetes (DOKS)** → apply
`kubectl apply -k deploy/k8s/`. For the shared PVC use the
[Spaces CSI driver](https://docs.digitalocean.com/products/kubernetes/how-to/use-spaces-csi-driver/)
(RWX volumes backed by a Spaces bucket — set that storage class in
`deploy/k8s/storage.yaml`); DO Block Storage volumes are **RWX-unsupported
(RWO only)**, so they're only fine if pipeline/train/dashboard pods are
pinned to a single node.

### 3. App Platform — dashboard only

App Platform services accept our `$PORT`-aware dashboard Dockerfile, but
its containers have **ephemeral filesystems and no fuse/volume mounts**, so
the pipeline/training jobs and shared local data don't fit there. Use it
only as the public dashboard front-end (with data synced in), or not at all.

## Which should *you* pick?

- **Just want it running:** Option A (one Hetzner VM + Compose).
- **Want it cheap and public-demoable:** Option A for pipeline, dashboard
  on Streamlit Cloud reading a synced copy of `data/metrics|shards`.
- **Team/production, will scale:** Option B (managed k8s or k3s) + EFS/
  Filestore/Azure Files or JuiceFS-on-R2/S3 for the PVC.
- **No servers at all:** Option C + R2/B2 bucket (free tier likely covers you).
