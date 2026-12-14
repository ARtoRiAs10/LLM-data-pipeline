"""
Training dataset that reads directly from the sharded Parquet files the
pipeline produces (data/shards/*.parquet), the same "read shards straight
into the training loop" pattern real pretraining data loaders use instead of
materializing the whole corpus in memory.

Each parquet row holds a variable-length `token_ids` list (one row per
source document). We concatenate token streams within a shard and slice
fixed-length (seq_len + 1) windows for next-token-prediction, padding the
tail with <pad> so partial windows are never silently dropped.
"""

import glob
import os

import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset

from config import SEQ_LEN, SHARDS_DIR


class ShardedTokenDataset(IterableDataset):
    def __init__(self, shards_dir: str = SHARDS_DIR, seq_len: int = SEQ_LEN, pad_id: int = 0):
        super().__init__()
        self.shard_paths = sorted(glob.glob(os.path.join(shards_dir, "*.parquet")))
        if not self.shard_paths:
            raise FileNotFoundError(
                f"No shard parquet files found in {shards_dir}. Run the pipeline job first."
            )
        self.seq_len = seq_len
        self.pad_id = pad_id

    def _iter_shard(self, path):
        # Stream row-groups/batches instead of pq.read_table(): the old code
        # materialised the entire shard in memory, defeating the point of
        # sharding for IterableDataset training. A small rolling buffer
        # carries the cross-batch remainder window-by-window.
        pf = pq.ParquetFile(path)
        buffer: list[int] = []

        def _rows():
            for batch in pf.iter_batches(batch_size=256, columns=["token_ids"]):
                yield from batch.column(0).to_pylist()

        for row in _rows():
            buffer.extend(row)
            n = self.seq_len + 1
            while len(buffer) >= n:
                window, buffer = buffer[:n], buffer[n - 1 :]
                x = torch.tensor(window[:-1], dtype=torch.long)
                y = torch.tensor(window[1:], dtype=torch.long)
                yield x, y
        # Tail window (padded) -- same semantics as the previous version.
        all_ids = buffer
        if len(all_ids) >= 2:
            n = self.seq_len + 1
            window = all_ids[:n]
            if len(window) < n:
                window = window + [self.pad_id] * (n - len(window))
            x = torch.tensor(window[:-1], dtype=torch.long)
            y = torch.tensor(window[1:], dtype=torch.long)
            yield x, y

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        paths = self.shard_paths
        if worker_info is not None:
            paths = paths[worker_info.id :: worker_info.num_workers]
        for p in paths:
            yield from self._iter_shard(p)
