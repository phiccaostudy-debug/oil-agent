"""Unified State Manifold Index S^{d_route - 1} for MEMORY_CHUNK and TOOL_SKILL nodes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from ssm_agent.core.types import NodeKind, UnifiedIndexNode


class UnifiedStateIndex:
    """
    Chỉ mục Đa tạp Không gian Trạng thái Thống nhất S^{d_route - 1}
    quản lý chung cả MEMORY_CHUNK và TOOL_SKILL trong bộ đệm tensor liên tục.
    """

    def __init__(self, d_route: int = 256, device: str = "cpu", initial_capacity: int = 256) -> None:
        self._d_route = d_route
        self._device = torch.device(device)
        self._capacity = max(16, initial_capacity)
        self._size = 0

        self._nodes: list[UnifiedIndexNode] = []
        self._id_to_pos: dict[str, int] = {}
        self._sem_buf = torch.zeros((self._capacity, d_route), dtype=torch.float32, device=self._device)
        self._ctx_buf = torch.zeros((self._capacity, d_route), dtype=torch.float32, device=self._device)

    @property
    def d_route(self) -> int:
        return self._d_route

    @property
    def size(self) -> int:
        return self._size

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self._capacity:
            return
        new_cap = max(needed, self._capacity * 2)
        new_sem = torch.zeros((new_cap, self._d_route), dtype=torch.float32, device=self._device)
        new_ctx = torch.zeros((new_cap, self._d_route), dtype=torch.float32, device=self._device)
        if self._size > 0:
            new_sem[: self._size].copy_(self._sem_buf[: self._size])
            new_ctx[: self._size].copy_(self._ctx_buf[: self._size])
        self._sem_buf = new_sem
        self._ctx_buf = new_ctx
        self._capacity = new_cap

    def upsert_node(self, node: UnifiedIndexNode) -> int:
        sem_vec = F.normalize(node.semantic_key.detach().to(self._device, dtype=torch.float32), dim=-1)
        ctx_vec = F.normalize(node.state_affinity_key.detach().to(self._device, dtype=torch.float32), dim=-1)
        node.semantic_key = sem_vec
        node.state_affinity_key = ctx_vec

        if node.node_id in self._id_to_pos:
            pos = self._id_to_pos[node.node_id]
            self._nodes[pos] = node
            self._sem_buf[pos].copy_(sem_vec)
            self._ctx_buf[pos].copy_(ctx_vec)
            return pos

        pos = self._size
        self._ensure_capacity(pos + 1)
        self._nodes.append(node)
        self._id_to_pos[node.node_id] = pos
        self._sem_buf[pos].copy_(sem_vec)
        self._ctx_buf[pos].copy_(ctx_vec)
        self._size += 1
        return pos

    def query(
        self,
        q_sem: torch.Tensor,
        q_ctx: torch.Tensor,
        node_kind: NodeKind | None = None,
        top_k: int = 10,
        alpha_sem: float = 0.55,
        beta_ctx: float = 0.45,
    ) -> list[tuple[UnifiedIndexNode, float, float]]:
        if self._size == 0 or top_k <= 0:
            return []

        q_sem_n = F.normalize(q_sem.detach().to(self._device, dtype=torch.float32), dim=-1)
        q_ctx_n = F.normalize(q_ctx.detach().to(self._device, dtype=torch.float32), dim=-1)

        with torch.no_grad():
            sem_scores = self._sem_buf[: self._size] @ q_sem_n
            ctx_scores = self._ctx_buf[: self._size] @ q_ctx_n
            total_scores = alpha_sem * sem_scores + beta_ctx * ctx_scores

            if node_kind is not None:
                mask = torch.tensor(
                    [n.node_kind == node_kind for n in self._nodes],
                    dtype=torch.bool,
                    device=self._device,
                )
                valid_count = int(mask.sum().item())
                if valid_count == 0:
                    return []
                total_scores = total_scores.masked_fill(~mask, float("-inf"))
                k = min(top_k, valid_count)
            else:
                k = min(top_k, self._size)

            _, top_indices = torch.topk(total_scores, k=k, largest=True, sorted=True)

        results: list[tuple[UnifiedIndexNode, float, float]] = []
        for idx_t in top_indices.tolist():
            results.append(
                (
                    self._nodes[idx_t],
                    float(sem_scores[idx_t].item()),
                    float(ctx_scores[idx_t].item()),
                )
            )
        return results

    def update_skill_affinity_ema(
        self,
        skill_id: str,
        projected_state_vec: torch.Tensor,
        ema_rate: float = 0.05,
    ) -> None:
        node_id = f"skill:{skill_id}"
        pos = self._id_to_pos.get(node_id)
        if pos is None:
            return
        state_vec = F.normalize(projected_state_vec.detach().to(self._device, dtype=torch.float32), dim=-1)
        updated = F.normalize(
            (1.0 - ema_rate) * self._ctx_buf[pos] + ema_rate * state_vec,
            dim=-1,
        )
        self._ctx_buf[pos].copy_(updated)
        self._nodes[pos].state_affinity_key = updated.clone()

    def get_skill_semantic_matrix(self, skill_ids: Sequence[str]) -> torch.Tensor:
        if not skill_ids:
            return torch.zeros((0, self._d_route), dtype=torch.float32, device=self._device)
        rows: list[torch.Tensor] = []
        for sid in skill_ids:
            pos = self._id_to_pos.get(f"skill:{sid}")
            if pos is None:
                rows.append(torch.zeros(self._d_route, dtype=torch.float32, device=self._device))
            else:
                rows.append(self._sem_buf[pos])
        return torch.stack(rows, dim=0)

    def get_nodes(self, node_kind: NodeKind | None = None) -> list[UnifiedIndexNode]:
        if node_kind is None:
            return list(self._nodes)
        return [n for n in self._nodes if n.node_kind == node_kind]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            "sem_keys": self._sem_buf[: self._size].cpu(),
            "ctx_keys": self._ctx_buf[: self._size].cpu(),
        }
        save_file(tensors, str(path))
        meta = {
            "d_route": self._d_route,
            "nodes": [
                {
                    "node_id": n.node_id,
                    "node_kind": str(n.node_kind),
                    "salience": n.salience,
                    "created_step": n.created_step,
                    "target_id": n.target_id,
                }
                for n in self._nodes
            ],
        }
        path.with_suffix(".nodes.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> UnifiedStateIndex:
        path = Path(path)
        meta = json.loads(path.with_suffix(".nodes.json").read_text(encoding="utf-8"))
        tensors = load_file(str(path), device=device)
        sem_keys = tensors["sem_keys"]
        ctx_keys = tensors["ctx_keys"]
        n_nodes = len(meta["nodes"])

        idx = cls(d_route=int(meta["d_route"]), device=device, initial_capacity=max(16, n_nodes))
        for i, item in enumerate(meta["nodes"]):
            node = UnifiedIndexNode(
                node_id=item["node_id"],
                node_kind=NodeKind(item["node_kind"]),
                semantic_key=sem_keys[i],
                state_affinity_key=ctx_keys[i],
                salience=float(item["salience"]),
                created_step=int(item["created_step"]),
                target_id=item["target_id"],
            )
            idx.upsert_node(node)
        return idx
