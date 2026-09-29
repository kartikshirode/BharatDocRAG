"""Experiment configuration: loading, validation, hashing.

The config format is frozen in week 1. `extra="forbid"` everywhere means
a typo in a config file is an error, not a silently ignored key. Every
artifact path embeds the config hash so identical configs never
recompute and two different configs can never collide.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from indicrag_bench.schema import LANGUAGES, SourceType


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["fixed", "structure", "semantic"]
    size_tokens: int = 256
    overlap_tokens: int = 32

    @model_validator(mode="after")
    def sane_sizes(self) -> "ChunkingConfig":
        if self.size_tokens < 1:
            raise ValueError("size_tokens must be at least 1")
        if not (0 <= self.overlap_tokens < self.size_tokens):
            raise ValueError("overlap_tokens must be >= 0 and smaller than size_tokens")
        return self


class EmbeddingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    batch_size: int = 32


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["dense", "hybrid"]
    top_k: int = 10
    # RRF constant for hybrid fusion; ignored in dense mode. 60 is the
    # standard value from the original RRF paper.
    rrf_k: int = 60

    @model_validator(mode="after")
    def sane_values(self) -> "RetrievalConfig":
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be at least 1")
        return self


class RerankerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    top_k_in: int = 20


class GeneratorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    max_new_tokens: int = 512


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    languages: list[str]
    source_type: SourceType = SourceType.CLEAN_TEXT
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    reranker: RerankerConfig | None = None
    generator: GeneratorConfig | None = None
    seed: int = 42

    @field_validator("languages")
    @classmethod
    def known_languages(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("languages must not be empty")
        unknown = [lang for lang in v if lang not in LANGUAGES]
        if unknown:
            raise ValueError(f"unknown languages {unknown}, expected subset of {LANGUAGES}")
        # Sorted and de-duplicated so [hi, mr] and [mr, hi] hash identically.
        return sorted(set(v))


def load_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(raw)


def config_hash(cfg: ExperimentConfig) -> str:
    """Stable 12-hex-char hash of the config content.

    Serialized with sorted keys so formatting and key order in the YAML
    never change the hash; only actual values do.
    """
    canonical = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def artifact_dir(cfg: ExperimentConfig, root: str | Path = "artifacts") -> Path:
    return Path(root) / f"{cfg.name}-{config_hash(cfg)}"
