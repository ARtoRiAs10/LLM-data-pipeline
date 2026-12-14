"""Guard tests for deployment artifacts (Dockerfiles, compose, k8s).

These run without Docker/Kubernetes: they parse the files and assert the
production invariants (pinned images, non-root, resource limits, probes,
no :latest) so a manifest edit can't silently regress them.
"""

import os

import pytest

yaml = pytest.importorskip("yaml")

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(PROJ)
K8S = os.path.join(ROOT, "deploy", "k8s")


def _load_all(name):
    with open(os.path.join(K8S, name)) as f:
        return [d for d in yaml.safe_load_all(f) if d]


def _workload_containers(doc):
    tmpl = doc.get("spec", {}).get("template", {})
    if not tmpl:  # CronJob: spec.jobTemplate.spec.template
        tmpl = doc["spec"]["jobTemplate"]["spec"]["template"]
    return tmpl["spec"]["containers"], tmpl["spec"]


def test_dockerfiles_exist_run_nonroot_and_pin_bases():
    for name in ("Dockerfile", "Dockerfile.pipeline", "Dockerfile.train"):
        text = open(os.path.join(PROJ, name)).read()
        assert "FROM python:3.12-slim" in text, name
        assert "\nUSER appuser" in text, name
        assert ":latest" not in text, name
    pipeline = open(os.path.join(PROJ, "Dockerfile.pipeline")).read()
    assert "openjdk-17" in pipeline and "pyspark==3.5.1" in pipeline
    assert "deploy-entrypoint.sh" in pipeline
    train = open(os.path.join(PROJ, "Dockerfile.train")).read()
    assert "training.train_ddp" in train


def test_compose_has_pipeline_and_train_profiles():
    doc = yaml.safe_load(open(os.path.join(PROJ, "docker-compose.yml")))
    services = doc["services"]
    assert services["pipeline"]["profiles"] == ["pipeline"]
    assert services["train"]["profiles"] == ["train"]
    assert "Dockerfile.pipeline" in str(services["pipeline"]["build"])
    assert "Dockerfile.train" in str(services["train"]["build"])
    # infra ports stay localhost-only
    for svc in ("kafka", "zookeeper", "dashboard"):
        for port in services[svc]["ports"]:
            assert str(port).startswith("127.0.0.1:"), (svc, port)


def test_k8s_all_manifests_parse_and_images_are_pinned():
    files = [f for f in os.listdir(K8S) if f.endswith(".yaml") and f != "kustomization.yaml"]
    workloads = 0
    for fname in files:
        for doc in _load_all(fname):
            if doc["kind"] in ("Deployment", "Job", "CronJob"):
                workloads += 1
                containers, podspec = _workload_containers(doc)
                assert podspec["securityContext"]["runAsNonRoot"] is True
                for c in containers:
                    assert ":latest" not in c["image"], (fname, c["image"])
                    assert ":" in c["image"].rsplit("/", 1)[-1], c["image"]
                    assert c["resources"]["limits"], (fname, "no resource limits")
                    assert c["resources"]["requests"], (fname, "no resource requests")
    assert workloads >= 5  # dashboard, pipeline Job+CronJob, producer, train


def test_k8s_dashboard_has_probes_and_service():
    docs = _load_all("dashboard.yaml")
    dep = next(d for d in docs if d["kind"] == "Deployment")
    containers, _ = _workload_containers(dep)
    assert containers[0]["readinessProbe"]["httpGet"]["path"] == "/healthz"
    assert containers[0]["livenessProbe"]["httpGet"]["path"] == "/healthz"
    svc = next(d for d in docs if d["kind"] == "Service")
    assert svc["spec"]["type"] == "ClusterIP"


def test_k8s_jobs_are_bounded_and_restart_never():
    for fname in ("pipeline-job.yaml", "producer-cronjob.yaml", "train-job.yaml"):
        for doc in _load_all(fname):
            if doc["kind"] in ("Job", "CronJob"):
                spec = doc["spec"] if doc["kind"] == "Job" else doc["spec"]["jobTemplate"]["spec"]
                assert spec["activeDeadlineSeconds"] > 0, fname
                _, podspec = _workload_containers(doc)
                assert podspec["restartPolicy"] == "Never", fname


def test_kustomization_lists_all_applied_files():
    doc = yaml.safe_load(open(os.path.join(K8S, "kustomization.yaml")))
    for name in (
        "namespace.yaml",
        "configmap.yaml",
        "storage.yaml",
        "dashboard.yaml",
        "pipeline-job.yaml",
        "producer-cronjob.yaml",
        "train-job.yaml",
    ):
        assert name in doc["resources"], name
    assert "ingress.yaml" not in doc["resources"]  # needs real host/TLS first


def test_streamlit_cloud_dashboard_requirements_and_config():
    """Root requirements.txt is what Streamlit Community Cloud installs."""
    req = open(os.path.join(ROOT, "requirements.txt")).read()
    assert "streamlit" in req and "pandas" in req
    # dashboard-only: heavy pipeline deps must not leak into the cloud app
    for heavy in ("torch", "airflow", "pyspark", "datasketch", "kafka"):
        assert heavy not in req, heavy
    import tomllib

    with open(os.path.join(ROOT, ".streamlit", "config.toml"), "rb") as f:
        cfg = tomllib.load(f)
    assert cfg["server"]["headless"] is True
    assert cfg["browser"]["gatherUsageStats"] is False


def test_dashboard_dockerfile_honours_paas_port():
    text = open(os.path.join(PROJ, "Dockerfile")).read()
    assert "${PORT:-8501}" in text  # Render/Fly/Railway inject $PORT
    assert "JSONArgsRecommended" in text  # shell-form CMD is intentional, documented


def test_digitalocean_artifacts():
    do_dir = os.path.join(ROOT, "deploy", "digitalocean")
    user_data = open(os.path.join(do_dir, "user-data.sh")).read()
    assert "docker-compose-v2" in user_data
    assert "--profile pipeline" in user_data and "--profile dashboard" in user_data
    assert "check_storage_mount.py" in user_data
    assert "swapfile" in user_data  # small droplets need swap to build images
    caddy = open(os.path.join(do_dir, "Caddyfile.example")).read()
    assert "reverse_proxy 127.0.0.1:8501" in caddy
