"""Hybrid Latent-Text Bridge: lightweight frozen embedder, metadata featurizer, and XML briefing renderer."""

from .embedder import (
    DeterministicHashEmbedder,
    FastEmbedAdapter,
    build_embedder,
    extract_structural_features,
)
from .frame_renderer import CognitiveFrameRenderer

__all__ = [
    "CognitiveFrameRenderer",
    "DeterministicHashEmbedder",
    "FastEmbedAdapter",
    "build_embedder",
    "extract_structural_features",
]
