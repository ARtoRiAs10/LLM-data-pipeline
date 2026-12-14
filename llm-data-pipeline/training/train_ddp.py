"""
Distributed training entrypoint for the tiny decoder-only LM, following the
standard torchrun DDP pattern: init process group -> wrap model in
DistributedDataParallel -> DistributedSampler-free sharded IterableDataset
(each rank reads a disjoint slice of shard files) -> train loop logging loss
to the pipeline's own metrics log so the dashboard can plot it live.

This is the final task the Airflow DAG triggers, reading straight from the
Parquet shards produced by spark_pipeline/pipeline_job.py - no separate
"export the dataset" step.

Single-process (CPU/dev) run:
    python -m training.train_ddp --steps 200 --batch-size 8

Multi-process DDP run (e.g. 4 GPUs on one node):
    torchrun --standalone --nproc_per_node=4 -m training.train_ddp --steps 2000
"""

import argparse
import os
import random
import time
import uuid

import numpy as np
import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from config import CHECKPOINT_DIR, SEQ_LEN
from spark_pipeline.metrics import log_train_step
from spark_pipeline.tokenizer_utils import TOKENIZER_PATH
from training.dataset import ShardedTokenDataset
from training.model import TinyDecoderLM


def seed_everything(seed: int) -> None:
    """Seed python/numpy/torch RNGs so a training run is reproducible."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_distributed():
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def setup_ddp():
    dist.init_process_group(backend="gloo" if not torch.cuda.is_available() else "nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if torch.cuda.is_available():
        torch.cuda.set_device(rank % torch.cuda.device_count())
        device = torch.device(f"cuda:{rank % torch.cuda.device_count()}")
    else:
        device = torch.device("cpu")
    return rank, world_size, device


def main():
    ap = argparse.ArgumentParser(description="Train the tiny decoder LM from pipeline shards.")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    args = ap.parse_args()
    seed_everything(args.seed)

    distributed = is_distributed()
    if distributed:
        rank, world_size, device = setup_ddp()
    else:
        rank, world_size, device = (
            0,
            1,
            (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")),
        )

    run_id = args.run_id or f"train-{uuid.uuid4().hex[:8]}"

    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    vocab_size = tokenizer.get_vocab_size()

    dataset = ShardedTokenDataset(
        seq_len=SEQ_LEN,
        pad_id=(
            tokenizer.token_to_id("<pad>") if tokenizer.token_to_id("<pad>") is not None else 0
        ),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, drop_last=True)

    model = TinyDecoderLM(
        vocab_size=vocab_size,
        seq_len=SEQ_LEN,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
    ).to(device)
    if distributed:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    step = 0
    epoch = 0
    t_last = time.time()
    tokens_since_log = 0
    data_iter = iter(loader)
    model.train()
    while step < args.steps:
        try:
            x, y = next(data_iter)
        except StopIteration:
            epoch += 1
            data_iter = iter(loader)
            try:
                x, y = next(data_iter)
            except StopIteration as exc:
                raise RuntimeError(
                    "training dataset yielded no batches (no usable shards?)"
                ) from exc

        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)

        optim.zero_grad()
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optim.step()

        step += 1
        tokens_since_log += x.numel() * world_size

        if rank == 0 and step % args.log_every == 0:
            now = time.time()
            tok_per_sec = tokens_since_log / max(now - t_last, 1e-6)
            log_train_step(
                run_id, step, epoch=epoch, loss=loss.item(), lr=args.lr, tokens_per_sec=tok_per_sec
            )
            print(f"[train:{run_id}] step={step} loss={loss.item():.4f} tok/s={tok_per_sec:.1f}")
            t_last, tokens_since_log = now, 0

    if rank == 0:
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"{run_id}.pt")
        state = (model.module if distributed else model).state_dict()
        # Atomic checkpoint: a crash mid-save must not leave a truncated
        # .pt that a later resume would choke on.
        tmp_path = ckpt_path + ".tmp"
        torch.save(state, tmp_path)
        os.replace(tmp_path, ckpt_path)
        print(f"[train:{run_id}] saved checkpoint to {ckpt_path}")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
