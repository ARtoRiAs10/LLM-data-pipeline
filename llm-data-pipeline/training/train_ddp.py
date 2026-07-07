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
import time
import uuid

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from config import SEQ_LEN, VOCAB_SIZE, CHECKPOINT_DIR
from tokenizers import Tokenizer
from spark_pipeline.tokenizer_utils import TOKENIZER_PATH
from spark_pipeline.metrics import log_train_step
from training.model import TinyDecoderLM
from training.dataset import ShardedTokenDataset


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
    args = ap.parse_args()

    distributed = is_distributed()
    if distributed:
        rank, world_size, device = setup_ddp()
    else:
        rank, world_size, device = 0, 1, (torch.device("cuda") if torch.cuda.is_available()
                                           else torch.device("cpu"))

    run_id = args.run_id or f"train-{uuid.uuid4().hex[:8]}"

    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    vocab_size = tokenizer.get_vocab_size()

    dataset = ShardedTokenDataset(seq_len=SEQ_LEN, pad_id=tokenizer.token_to_id("<pad>") or 0)
    loader = DataLoader(dataset, batch_size=args.batch_size, drop_last=True)

    model = TinyDecoderLM(vocab_size=vocab_size, seq_len=SEQ_LEN, d_model=args.d_model,
                           n_layers=args.n_layers, n_heads=args.n_heads).to(device)
    if distributed:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    step = 0
    t_last = time.time()
    tokens_since_log = 0
    data_iter = iter(loader)
    model.train()
    while step < args.steps:
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x, y = next(data_iter)

        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)

        optim.zero_grad()
        loss.backward()
        optim.step()

        step += 1
        tokens_since_log += x.numel() * world_size

        if rank == 0 and step % args.log_every == 0:
            now = time.time()
            tok_per_sec = tokens_since_log / max(now - t_last, 1e-6)
            log_train_step(run_id, step, epoch=0, loss=loss.item(),
                            lr=args.lr, tokens_per_sec=tok_per_sec)
            print(f"[train:{run_id}] step={step} loss={loss.item():.4f} "
                  f"tok/s={tok_per_sec:.1f}")
            t_last, tokens_since_log = now, 0

    if rank == 0:
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"{run_id}.pt")
        state = (model.module if distributed else model).state_dict()
        torch.save(state, ckpt_path)
        print(f"[train:{run_id}] saved checkpoint to {ckpt_path}")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
