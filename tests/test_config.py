from pathlib import Path

import pytest
from pydantic import ValidationError

from indicrag_bench.config import ExperimentConfig, config_hash, load_config

REPO = Path(__file__).resolve().parent.parent

BASE = dict(
    name="t",
    languages=["hi", "mr"],
    chunking={"strategy": "fixed", "size_tokens": 256, "overlap_tokens": 32},
    embedding={"model": "BAAI/bge-m3"},
    retrieval={"mode": "dense", "top_k": 10},
)


def test_example_config_loads_and_hash_is_stable():
    path = REPO / "configs" / "experiment.example.yaml"
    h1 = config_hash(load_config(path))
    h2 = config_hash(load_config(path))
    assert h1 == h2
    assert len(h1) == 12


def test_hash_ignores_language_order():
    a = ExperimentConfig(**{**BASE, "languages": ["hi", "mr"]})
    b = ExperimentConfig(**{**BASE, "languages": ["mr", "hi"]})
    assert config_hash(a) == config_hash(b)


def test_hash_changes_on_value_change():
    a = ExperimentConfig(**BASE)
    b = ExperimentConfig(**{**BASE, "retrieval": {"mode": "hybrid", "top_k": 10}})
    assert config_hash(a) != config_hash(b)


def test_unknown_keys_rejected():
    with pytest.raises(ValidationError):
        ExperimentConfig(**{**BASE, "surprise": 1})
    with pytest.raises(ValidationError):
        ExperimentConfig(**{**BASE, "chunking": {"strategy": "fixed", "typo_key": 5}})


def test_unknown_language_rejected():
    with pytest.raises(ValidationError):
        ExperimentConfig(**{**BASE, "languages": ["hi", "xx"]})
