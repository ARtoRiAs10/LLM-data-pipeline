import os
import subprocess
import sys

import pytest

import config
from config import load_config


def test_defaults_are_valid_and_match_legacy_constants():
    cfg = load_config({})
    assert cfg.kafka_topic == "raw-documents"
    assert cfg.docs_per_shard == 500
    assert cfg.pipeline_version == config.PIPELINE_VERSION
    assert cfg.raw_dir.endswith(os.path.join("data", "raw"))


def test_env_overrides_apply(tmp_path):
    cfg = load_config(
        {
            "PIPELINE_ROOT": str(tmp_path),
            "VOCAB_SIZE": "1234",
            "ALLOWED_LANGUAGES": "en,fr",
            "MIN_ALPHA_RATIO": "0.5",
        }
    )
    assert cfg.root_dir == str(tmp_path)
    assert cfg.vocab_size == 1234
    assert cfg.allowed_languages == frozenset({"en", "fr"})
    assert cfg.min_alpha_ratio == 0.5


def test_nonexistent_pipeline_root_fails_fast():
    with pytest.raises(ValueError, match="PIPELINE_ROOT"):
        load_config({"PIPELINE_ROOT": "/nonexistent/definitely-not-here"})


@pytest.mark.parametrize(
    "env",
    [
        {"MIN_ALPHA_RATIO": "1.5"},
        {"MAX_SYMBOL_RATIO": "-0.1"},
        {"DOCS_PER_SHARD": "0"},
        {"VOCAB_SIZE": "4"},
        {"SEQ_LEN": "1"},
        {"LSH_JACCARD_THRESHOLD": "0"},
        {"MIN_DOC_CHARS": "500", "MAX_DOC_CHARS": "10"},
        {"ALLOWED_LANGUAGES": ""},
        {"KAFKA_TOPIC": "  "},
    ],
)
def test_invalid_ranges_rejected(env):
    env = {"PIPELINE_ROOT": os.path.dirname(config.__file__), **env}
    if env.get("ALLOWED_LANGUAGES") == "":
        env["ALLOWED_LANGUAGES"] = " , "
    with pytest.raises(ValueError, match="Invalid pipeline configuration"):
        load_config(env)


def test_non_numeric_env_fails_fast_naming_the_problem():
    with pytest.raises((ValueError, TypeError)):
        load_config({"PIPELINE_ROOT": os.path.dirname(config.__file__), "MIN_DOC_CHARS": "banana"})


def test_import_has_no_filesystem_side_effects(tmp_path):
    """Regression: importing config used to mkdir data/ as a side effect."""
    root = tmp_path / "fresh-root"
    root.mkdir()
    proj = os.path.dirname(os.path.abspath(config.__file__))
    code = f"import sys; sys.path.insert(0, {proj!r}); import config"
    env = {**os.environ, "PIPELINE_ROOT": str(root)}
    subprocess.run(  # noqa: S603 - fixed argv, test-only
        [sys.executable, "-c", code],
        env=env,
        check=True,
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert not (root / "data").exists()


def test_ensure_dirs_creates_layout(tmp_path):
    cfg = load_config({"PIPELINE_ROOT": str(tmp_path)})
    created = config.ensure_dirs(cfg)
    assert len(created) == 6
    assert all(os.path.isdir(d) for d in created)
