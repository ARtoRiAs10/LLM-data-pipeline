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

from config import SHARDS_DIR, SEQ_LEN


class ShardedTokenDataset(IterableDataset):
    def __init__(self, shards_dir: str = SHARDS_DIR, seq_len: int = SEQ_LEN, pad_id: int = 0):
        super().__init__()
        self.shard_paths = sorted(glob.glob(os.path.join(shards_dir, "*.parquet")))
        if not self.shard_paths:
            raise FileNotFoundError(f"No shard parquet files found in {shards_dir}. "
                                     f"Run the pipeline job first.")
        self.seq_len = seq_len
        self.pad_id = pad_id

    def _iter_shard(self, path):
        table = pq.read_table(path, columns=["token_ids"])
        all_ids = []
        for row in table.column("token_ids").to_pylist():
            all_ids.extend(row)
        # slice into (seq_len + 1) windows -> (input, target) pairs
        n = self.seq_len + 1
        for i in range(0, len(all_ids) - 1, self.seq_len):
            window = all_ids[i:i + n]
            if len(window) < n:
                window = window + [self.pad_id] * (n - len(window))
            x = torch.tensor(window[:-1], dtype=torch.long)
            y = torch.tensor(window[1:], dtype=torch.long)
            yield x, y

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        paths = self.shard_paths
        if worker_info is not None:
            paths = paths[worker_info.id::worker_info.num_workers]
        for p in paths:
            yield from self._iter_shard(p)
