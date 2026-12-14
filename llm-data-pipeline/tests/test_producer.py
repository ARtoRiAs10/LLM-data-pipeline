import pytest

import kafka_stream.producer as producer
from kafka_stream.producer import emit_batch, get_kafka_producer


def test_emit_batch_seeded_reproducible_texts():
    a = emit_batch(30, 0.2, 0.1, seed=123)
    b = emit_batch(30, 0.2, 0.1, seed=123)
    assert [d["text"] for d in a] == [d["text"] for d in b]
    assert [d["source_id"] for d in a] == [d["source_id"] for d in b]


def test_emit_batch_unseeded_shape():
    batch = emit_batch(10, 0.0, 0.0)
    assert len(batch) == 10
    assert all(set(d) >= {"doc_id", "source_id", "text"} for d in batch)


def test_emit_batch_exact_dupe_rate_one_repeats_text():
    batch = emit_batch(6, dupe_rate=0.0, exact_dupe_rate=1.0, seed=1)
    assert len({d["text"] for d in batch}) == 1
    assert len({d["doc_id"] for d in batch}) == 6


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dupe_rate": 1.5, "exact_dupe_rate": 0.0},
        {"dupe_rate": 0.0, "exact_dupe_rate": -0.1},
    ],
)
def test_emit_batch_rejects_out_of_range_rates(kwargs):
    with pytest.raises(ValueError, match="must be in \\[0, 1\\]"):
        emit_batch(5, seed=1, **kwargs)


def test_emit_batch_negative_n_rejected_and_zero_ok():
    with pytest.raises(ValueError, match="n must be >= 0"):
        emit_batch(-1, 0.0, 0.0)
    assert emit_batch(0, 0.0, 0.0) == []


def test_get_kafka_producer_falls_back_when_broker_down(monkeypatch):
    class Boom:
        def __init__(self, **kw):
            raise RuntimeError("no broker")

    import sys
    import types

    fake = types.ModuleType("kafka")
    fake.KafkaProducer = Boom
    monkeypatch.setitem(sys.modules, "kafka", fake)
    assert get_kafka_producer() is None


def test_run_file_fallback_writes_jsonl(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(producer, "RAW_DIR", str(tmp_path))
    monkeypatch.setattr(producer, "get_kafka_producer", lambda: None)
    monkeypatch.setattr(producer.time, "sleep", lambda *_a, **_k: None)
    producer.run(rate=3, duration=None, count=3, dupe_rate=0.0, exact_dupe_rate=0.0, seed=5)
    files = list(tmp_path.glob("stream_*.jsonl"))
    assert len(files) == 1
    lines = files[0].read_text().strip().splitlines()
    assert len(lines) == 3
    assert "total emitted: 3" in capsys.readouterr().out


def test_run_rejects_bad_args():
    with pytest.raises(ValueError, match="--rate"):
        producer.run(0, None, 1, 0.0, 0.0)
    with pytest.raises(ValueError, match="--duration"):
        producer.run(1, 0, None, 0.0, 0.0)
