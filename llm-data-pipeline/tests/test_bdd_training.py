"""BDD step definitions for tests/features/training.feature (pytest-bdd)."""

import os

import pytest
from pytest_bdd import given, scenario, then, when

torch = pytest.importorskip("torch")

from training.dataset import ShardedTokenDataset  # noqa: E402
from training.model import TinyDecoderLM  # noqa: E402


@pytest.fixture
def ctx():
    return {}


@scenario("training.feature", "Model forward and backward pass")
def test_bdd_model():
    pass


@scenario("training.feature", "Dataset windows come from parquet shards")
def test_bdd_dataset(tmp_path):
    pass


@given("a tiny decoder language model")
def _model(ctx):
    torch.manual_seed(0)
    ctx["model"] = TinyDecoderLM(vocab_size=100, seq_len=32, d_model=64, n_layers=1, n_heads=4)


@when("I run a forward and backward pass on random token ids")
def _fwd_bwd(ctx):
    x = torch.randint(0, 100, (2, 32))
    logits, loss = ctx["model"](x, x)
    ctx["logits"] = logits
    loss.backward()


@given("a parquet shard of token ids under an isolated root")
def _shard(ctx, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({"token_ids": [list(range(300))]})
    pq.write_table(table, os.path.join(str(tmp_path), "s.parquet"))
    ctx["ds"] = ShardedTokenDataset(shards_dir=str(tmp_path), seq_len=16)


@when("the sharded token dataset is iterated")
def _iterate(ctx):
    ctx["examples"] = list(ctx["ds"])


@then("logits have shape batch by sequence by vocab")
def _logits_shape(ctx):
    assert ctx["logits"].shape == (2, 32, 100)


@then("the embedding gradient is populated")
def _grad(ctx):
    assert ctx["model"].tok_emb.weight.grad is not None


@then("every example has the configured sequence length")
def _seq_len(ctx):
    assert ctx["examples"]
    assert all(x.shape == (16,) and y.shape == (16,) for x, y in ctx["examples"])
