#!/bin/sh
# Entrypoint for Dockerfile.pipeline. Select behaviour with MODE:
#   batch    (default) spark-submit pipeline_job.py --mode batch
#   stream   spark-submit pipeline_job.py --mode stream (needs Kafka)
#   producer python -m kafka_stream.producer (file fallback or Kafka sink)
set -eu
cd /app
MODE="${MODE:-batch}"
case "$MODE" in
  batch)
    exec spark-submit spark_pipeline/pipeline_job.py \
      --mode batch --input-path "${INPUT_PATH:-/app/data/raw}" "$@"
    ;;
  stream)
    exec spark-submit \
      --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
      spark_pipeline/pipeline_job.py \
      --mode stream --stream-duration "${STREAM_DURATION:-60}" "$@"
    ;;
  producer)
    exec python -m kafka_stream.producer \
      --count "${PRODUCE_COUNT:-2000}" --rate "${PRODUCE_RATE:-20}" "$@"
    ;;
  *)
    echo "unknown MODE=$MODE (expected batch|stream|producer)" >&2
    exit 64
    ;;
esac
