"""Pydantic configuration models for SMCA."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class SSMConfig(BaseModel):
    backbone: Literal["pytorch_s6", "hf_mamba"] = "pytorch_s6"
    d_model: int = Field(default=256, ge=32)
    d_state: int = Field(default=64, ge=8)
    num_layers: int = Field(default=2, ge=1)
    d_route: int = Field(default=256, ge=32)
    max_sketch_entries: int = Field(default=48, ge=4)
    sketch_prune_threshold: float = Field(default=1e-3, ge=0.0)


class EmbedderConfig(BaseModel):
    backend: Literal["hash", "fastembed"] = "hash"
    embedding_dim: int = Field(default=384, ge=64)
    model_name: str = "BAAI/bge-small-en-v1.5"


class MemoryConfig(BaseModel):
    log_filename: str = "raw_memory.jsonl"
    catalog_filename: str = "pointer_catalog.sqlite"
    max_segment_bytes: int = Field(default=2048, ge=256)
    overlap_lines: int = Field(default=2, ge=0)


class RoutingConfig(BaseModel):
    top_k: int = Field(default=5, ge=1)
    mmr_lambda: float = Field(default=0.70, ge=0.0, le=1.0)
    distill_token_budget: int = Field(default=350, ge=64)
    replan_surprise_threshold: float = Field(default=0.78, ge=0.0, le=1.0)


class OrchestratorConfig(BaseModel):
    max_replans_per_turn: int = Field(default=3, ge=0)
    max_tool_calls_per_step: int = Field(default=6, ge=1)
    planner_token_budget: int = Field(default=800, ge=128)
    retrieval_max_tokens: int = Field(default=1200, ge=128)


class AppConfig(BaseModel):
    ssm: SSMConfig = Field(default_factory=SSMConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> AppConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)
