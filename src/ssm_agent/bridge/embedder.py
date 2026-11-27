"""Lightweight CPU text embedder and deterministic structural featurizer."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Sequence

import torch
import torch.nn.functional as F

from ssm_agent.core.config import EmbedderConfig
from ssm_agent.core.protocols import TextEmbedder
from ssm_agent.core.types import EventType, MemoryRecord

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[^\W\d_]+", flags=re.UNICODE)
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_EVENT_ORDER: tuple[EventType, ...] = (
    EventType.USER_INPUT,
    EventType.PLAN_CREATED,
    EventType.STEP_THOUGHT,
    EventType.TOOL_CALL,
    EventType.TOOL_OUTPUT,
    EventType.ERROR_EVENT,
    EventType.SYSTEM_NOTE,
)


def _tokenize_features(text: str) -> list[tuple[str, float]]:
    """Tách từ, sub-tokens snake/camelCase, bigrams và char-4grams có trọng số."""
    raw_words = _WORD_RE.findall(text)
    features: list[tuple[str, float]] = []
    norm_words: list[str] = []

    for w in raw_words:
        w_low = w.lower()
        norm_words.append(w_low)
        features.append((f"w:{w_low}", 1.5))

        # Split snake_case and camelCase identifiers so technical symbols align strongly
        camel_parts = _CAMEL_SPLIT_RE.sub("_", w).split("_")
        if len(camel_parts) > 1:
            for part in camel_parts:
                p_low = part.lower()
                if len(p_low) >= 2:
                    features.append((f"sub:{p_low}", 2.0))

    for i in range(len(norm_words) - 1):
        features.append((f"bg:{norm_words[i]}_{norm_words[i + 1]}", 1.1))

    compact = re.sub(r"\s+", " ", text.lower()).strip()
    if len(compact) >= 4:
        # Cap char n-grams on very large strings to stay O(1) fast
        sample = compact[:1024]
        for i in range(len(sample) - 3):
            features.append((f"c4:{sample[i:i + 4]}", 0.35))

    return features


class DeterministicHashEmbedder:
    """
    Bộ nhúng văn bản CPU thuần không phụ thuộc mạng hay model ngoài (384d).
    Dùng signed feature hashing (blake2b) + TF log weighting + L2 normalization.
    """

    def __init__(self, embedding_dim: int = 384) -> None:
        self._dim = embedding_dim

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, self._dim), dtype=torch.float32)

        batch = torch.zeros((len(texts), self._dim), dtype=torch.float32)
        for row_idx, text in enumerate(texts):
            if not text or not text.strip():
                batch[row_idx, 0] = 1.0
                continue
            feats = _tokenize_features(text)
            counts = Counter(feats)
            vec = batch[row_idx]
            for (feat_key, base_w), freq in counts.items():
                digest = hashlib.blake2b(feat_key.encode("utf-8"), digest_size=8).digest()
                h_int = int.from_bytes(digest, "little")
                bucket = h_int % self._dim
                sign = 1.0 if ((h_int >> 63) & 1) == 0 else -1.0
                weight = base_w * (1.0 + math.log1p(freq))
                vec[bucket] += sign * weight

        return F.normalize(batch, p=2, dim=-1)


class FastEmbedAdapter:
    """Adapter tùy chọn dùng fastembed ONNX Runtime (nếu đã cài đặt)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", embedding_dim: int = 384) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        self._dim = embedding_dim

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, self._dim), dtype=torch.float32)
        embs = list(self._model.embed(list(texts)))
        tensor = torch.tensor(embs, dtype=torch.float32)
        return F.normalize(tensor, p=2, dim=-1)


def build_embedder(config: EmbedderConfig) -> TextEmbedder:
    if config.backend == "fastembed":
        try:
            return FastEmbedAdapter(
                model_name=config.model_name,
                embedding_dim=config.embedding_dim,
            )
        except Exception:
            return DeterministicHashEmbedder(embedding_dim=config.embedding_dim)
    return DeterministicHashEmbedder(embedding_dim=config.embedding_dim)


def extract_structural_features(record: MemoryRecord, raw_text: str) -> torch.Tensor:
    """
    Tạo vector đặc trưng cấu trúc f_meta(c_t) in R^{32}:
    - [0..6]: one-hot EventType
    - [7]: is_error flag
    - [8]: is_segmented_child flag
    - [9..13]: log1p anchor counts (paths, identifiers, numbers, error_codes, urls)
    - [14..16]: log1p byte_length, token_count, line_count
    - [17..19]: anchor density ratios
    - [20..31]: reserved normalized structural indicators
    """
    feat = torch.zeros(32, dtype=torch.float32)
    if record.event_type in _EVENT_ORDER:
        feat[_EVENT_ORDER.index(record.event_type)] = 1.0

    has_err = (
        record.event_type == EventType.ERROR_EVENT
        or len(record.anchors.error_codes) > 0
        or "error" in raw_text.lower()[:400]
        or "exception" in raw_text.lower()[:400]
    )
    feat[7] = 1.0 if has_err else 0.0
    feat[8] = 1.0 if record.pointer.parent_chunk_id is not None else 0.0

    feat[9] = math.log1p(len(record.anchors.file_paths)) / 4.0
    feat[10] = math.log1p(len(record.anchors.identifiers)) / 4.0
    feat[11] = math.log1p(len(record.anchors.numbers)) / 4.0
    feat[12] = math.log1p(len(record.anchors.error_codes)) / 4.0
    feat[13] = math.log1p(len(record.anchors.urls)) / 4.0

    feat[14] = math.log1p(record.pointer.byte_length) / 12.0
    feat[15] = math.log1p(record.token_count) / 10.0
    feat[16] = math.log1p(raw_text.count("\n") + 1) / 8.0

    denom = max(1.0, float(record.token_count))
    total_anchors = (
        len(record.anchors.file_paths)
        + len(record.anchors.identifiers)
        + len(record.anchors.numbers)
        + len(record.anchors.error_codes)
    )
    feat[17] = min(1.0, total_anchors / denom)
    feat[18] = min(1.0, len(record.anchors.numbers) / denom)
    feat[19] = min(1.0, len(record.anchors.file_paths) / denom)
    return feat
