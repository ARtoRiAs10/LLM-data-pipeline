import pytest

torch = pytest.importorskip("torch")

from training.model import Block, CausalSelfAttention, TinyDecoderLM  # noqa: E402


@pytest.fixture()
def tiny_model():
    torch.manual_seed(0)
    return TinyDecoderLM(vocab_size=100, seq_len=32, d_model=64, n_layers=2, n_heads=4)


def test_forward_shapes_and_loss(tiny_model):
    x = torch.randint(0, 100, (2, 32))
    logits, loss = tiny_model(x)
    assert logits.shape == (2, 32, 100)
    assert loss is None
    logits, loss = tiny_model(x, x)
    assert loss is not None and lossfinite(loss)


def lossfinite(loss):
    return bool(torch.isfinite(loss)) and loss.item() > 0


def test_weight_tying(tiny_model):
    assert tiny_model.head.weight is tiny_model.tok_emb.weight


def test_backward_populates_grads(tiny_model):
    x = torch.randint(0, 100, (2, 32))
    _, loss = tiny_model(x, x)
    loss.backward()
    assert tiny_model.tok_emb.weight.grad is not None


def test_invalid_head_count_raises_valueerror():
    with pytest.raises(ValueError, match="divisible"):
        CausalSelfAttention(d_model=65, n_heads=4)
    with pytest.raises(ValueError, match="dropout"):
        CausalSelfAttention(d_model=64, n_heads=4, dropout=1.5)


def test_invalid_hyperparameters_raise():
    with pytest.raises(ValueError):
        TinyDecoderLM(vocab_size=0, seq_len=32)
    with pytest.raises(ValueError):
        TinyDecoderLM(vocab_size=100, seq_len=0)


def test_overlong_sequence_and_wrong_rank_raise(tiny_model):
    with pytest.raises(ValueError, match="exceeds model seq_len"):
        tiny_model(torch.randint(0, 100, (1, 33)))
    with pytest.raises(ValueError, match="2-D"):
        tiny_model(torch.randint(0, 100, (32,)))


def test_block_and_causal_attention_shapes():
    attn = CausalSelfAttention(64, 4)
    out = attn(torch.randn(1, 8, 64))
    assert out.shape == (1, 8, 64)
    blk = Block(64, 4)
    assert blk(torch.randn(1, 8, 64)).shape == (1, 8, 64)


def test_tiny_overfit_loss_decreases(tiny_model):
    """Smoke: the model can drive loss down on a fixed batch (not memorised
    perfection -- just that forward/backward/optimiser actually learn)."""
    torch.manual_seed(1)
    x = torch.randint(0, 100, (4, 32))
    opt = torch.optim.AdamW(tiny_model.parameters(), lr=3e-3)
    losses = []
    for _ in range(15):
        _, loss = tiny_model(x, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
