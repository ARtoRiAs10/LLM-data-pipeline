# Model card — TinyDecoderLM (reference only)

- **What it is:** small decoder-only Transformer (`training/model.py`, default
  ~256-dim, 4 layers) used to prove the shard→training path end-to-end.
  **Not a production language model** and not trained to any quality bar.
- **Intended use:** pipeline smoke tests, DDP plumbing checks, loss-curve plumbing.
- **Training data:** the synthetic shards described in `docs/dataset-card.md`.
- **Metrics:** training loss logged to `data/metrics/train_metrics.jsonl`;
  no evaluation set, no benchmark claims. A loss-regression gate would belong
  here before any real training use.
- **Limits:** 512-token context by default (`SEQ_LEN`), BPE vocab trained
  per-corpus (ids are not portable across tokenizers), CPU-feasible by design.
