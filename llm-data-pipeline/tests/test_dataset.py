import os

import pytest

torch = pytest.importorskip("torch")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from training.dataset import ShardedTokenDataset  # noqa: E402


def write_shard(dirpath, rows, name="shard-1.parquet"):
    os.makedirs(dirpath, exist_ok=True)
    table = pa.table({"token_ids": rows})
    pq.write_table(table, os.path.join(dirpath, name))


def reference_windows(rows, seq_len, pad_id=0):
    """The pre-streaming implementation's window semantics."""
    all_ids = []
    for r in rows:
        all_ids.extend(r)
    n = seq_len + 1
    out = []
    if len(all_ids) >= 2:
        for i in range(0, len(all_ids) - 1, seq_len):
            w = all_ids[i : i + n]
            w = w + [pad_id] * (n - len(w))
            out.append(w)
    return out


def test_windows_match_reference_semantics(tmp_path):
    rows = [list(range(0, 50)), list(range(100, 160))]
    write_shard(str(tmp_path), rows)
    ds = ShardedTokenDataset(shards_dir=str(tmp_path), seq_len=16)
    got = []
    for x, y in ds:
        assert x.shape == (16,) and y.shape == (16,)
        got.append(x.tolist() + [y[-1].item()])
    assert got == reference_windows(rows, 16)


def test_tail_window_is_padded(tmp_path):
    rows = [[1, 2, 3, 4]]
    write_shard(str(tmp_path), rows)
    ds = ShardedTokenDataset(shards_dir=str(tmp_path), seq_len=8)
    windows = list(ds)
    assert len(windows) == 1
    x, y = windows[0]
    assert x.tolist()[:4] == [1, 2, 3, 4]
    assert set(x.tolist()[4:]) == {0}  # pad_id


def test_missing_shards_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="No shard parquet files"):
        ShardedTokenDataset(shards_dir=str(tmp_path / "empty"))


def test_multiple_shards_all_read(tmp_path):
    write_shard(str(tmp_path), [list(range(40))], name="a.parquet")
    write_shard(str(tmp_path), [list(range(40, 90))], name="b.parquet")
    ds = ShardedTokenDataset(shards_dir=str(tmp_path), seq_len=16)
    assert len(list(ds)) >= 6
