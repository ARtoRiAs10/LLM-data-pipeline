#!/bin/bash
# DigitalOcean Droplet "User data" (cloud-init) script for LLM-data-pipeline.
# Paste into: Droplet creation -> Advanced options -> User data.
# EDIT the three variables below first. Runs once at first boot; watch progress:
#   ssh root@<droplet-ip> journalctl -u cloud-final -f
#   docker logs   (via: docker compose ps in /opt/llm-data-pipeline/llm-data-pipeline)
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

REPO_URL="https://github.com/ARtoRiAs10/LLM-data-pipeline.git"  # <-- your fork/mirror
BRANCH="production-grade-upgrade"                              # <-- branch to deploy (main after merge)
APP_DIR="/opt/llm-data-pipeline"

# --- swap (image builds, esp. torch, OOM on small droplets without it) ---
if [ ! -f /swapfile ]; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile
  mkswap /swapfile && swapon /swapfile
  echo "/swapfile none swap sw 0 0" >> /etc/fstab
fi

# --- Docker Engine + Compose v2 (Ubuntu/Debian apt packages) ---
apt-get update -y
apt-get install -y git docker.io docker-compose-v2
systemctl enable --now docker

# --- fetch + configure ---
git clone --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
cd "$APP_DIR/llm-data-pipeline"
[ -f .env ] || cp .env.example .env

# --- verify local disk behaves for atomic writes, then boot the stack ---
python3 scripts/check_storage_mount.py "$APP_DIR/llm-data-pipeline" || true
docker compose up -d kafka zookeeper
docker compose --profile pipeline run --rm -e MODE=producer -e PRODUCE_COUNT=3000 pipeline
docker compose --profile pipeline run --rm pipeline
docker compose --profile dashboard up -d dashboard
# Training is opt-in (large image on a small droplet):
#   docker compose --profile train run --rm train --steps 200 --batch-size 8
echo "LLM-data-pipeline deployed. Dashboard: ssh -L 8501:127.0.0.1:8501 root@<droplet-ip> then http://localhost:8501"
