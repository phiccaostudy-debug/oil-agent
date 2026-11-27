"""Active State Attribution Sketch tracking surviving event contributions in h_t."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ssm_agent.core.types import ByteSpanPointer, EventType


@dataclass(slots=True)
class SketchEntryMeta:
    chunk_id: str
    sequence_num: int
    step_ingested: int
    event_type: EventType
    initial_salience: float
    surprise_score: float
    pointer: ByteSpanPointer
    preview: str


class ActiveStateSketch:
    """
    Duy trì tối đa max_entries tensor đóng góp c_i^{(t)} = Phi_{t,i} (B_bar_i * x_i).
    Ở mỗi bước t, suy giảm chính xác bằng ma trận A_bar_t và loại bỏ phần tử năng lượng thấp.
    """

    def __init__(self, max_entries: int = 48, prune_threshold: float = 1e-3) -> None:
        self._max_entries = max_entries
        self._prune_threshold = prune_threshold
        self._tensors: dict[str, torch.Tensor] = {}
        self._meta: dict[str, SketchEntryMeta] = {}

    def clear(self) -> None:
        self._tensors.clear()
        self._meta.clear()

    def step_update(
        self,
        last_a_bar: torch.Tensor,
        new_chunk_id: str,
        new_write_term: torch.Tensor,
        meta: SketchEntryMeta,
    ) -> dict[str, torch.Tensor]:
        a_decay = last_a_bar.detach()
        to_prune: list[str] = []
        for cid, tensor in self._tensors.items():
            tensor.mul_(a_decay)
            if float(torch.linalg.matrix_norm(tensor, ord="fro").item()) < self._prune_threshold:
                to_prune.append(cid)

        for cid in to_prune:
            self._tensors.pop(cid, None)
            self._meta.pop(cid, None)

        self._tensors[new_chunk_id] = new_write_term.detach().clone()
        self._meta[new_chunk_id] = meta

        if len(self._tensors) > self._max_entries:
            ranked = sorted(
                self._tensors.items(),
                key=lambda kv: float(torch.linalg.matrix_norm(kv[1], ord="fro").item()),
            )
            excess = len(self._tensors) - self._max_entries
            for cid, _ in ranked[:excess]:
                self._tensors.pop(cid, None)
                self._meta.pop(cid, None)

        return self._tensors

    def get_survival_scores(self) -> dict[str, float]:
        if not self._tensors:
            return {}
        raw = {
            cid: float(torch.linalg.matrix_norm(t, ord="fro").item())
            for cid, t in self._tensors.items()
        }
        max_norm = max(raw.values()) or 1.0
        return {cid: val / max_norm for cid, val in raw.items()}

    def get_ranked_entries(self) -> list[tuple[SketchEntryMeta, float]]:
        surv = self.get_survival_scores()
        entries = [
            (self._meta[cid], surv.get(cid, 0.0))
            for cid in self._tensors
            if cid in self._meta
        ]
        entries.sort(key=lambda pair: pair[1], reverse=True)
        return entries

    def export_tensors(self) -> dict[str, torch.Tensor]:
        return {cid: t.clone() for cid, t in self._tensors.items()}

    def export_meta(self) -> dict[str, SketchEntryMeta]:
        return dict(self._meta)

    def restore(self, tensors: dict[str, torch.Tensor], meta: dict[str, SketchEntryMeta]) -> None:
        self._tensors = {cid: t.clone() for cid, t in tensors.items()}
        self._meta = dict(meta)
