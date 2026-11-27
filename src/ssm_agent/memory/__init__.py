"""Lossless binary-offset raw memory storage, deterministic anchor extraction, and segmentation."""

from .anchor_extractor import extract_anchors
from .raw_store import RawMemoryStore
from .segmenter import compute_utf8_byte_segments

__all__ = [
    "RawMemoryStore",
    "compute_utf8_byte_segments",
    "extract_anchors",
]
