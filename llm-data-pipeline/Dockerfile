# Dashboard image (Streamlit). The pipeline/training jobs are not containerised
# here: they need Spark/Java and GPUs and are run via spark-submit / torchrun
# on the host or cluster (see docs/runbook.md).
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIPELINE_ROOT=/app

WORKDIR /app
COPY requirements.txt requirements-ops.txt ./
# Dashboard needs streamlit from the ops set plus the core deps.
RUN pip install -r requirements.txt "streamlit>=1.51.0"

COPY config.py ./
COPY dashboard/ ./dashboard/
COPY spark_pipeline/__init__.py ./spark_pipeline/__init__.py
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data/metrics /app/data/shards \
    && chown -R appuser:appuser /app/data
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/healthz', timeout=4)"

CMD ["streamlit", "run", "dashboard/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
