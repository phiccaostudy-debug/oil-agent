"""Unit tests for UnifiedStateIndex joint MEMORY_CHUNK and TOOL_SKILL manifold."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from ssm_agent.core.types import NodeKind, UnifiedIndexNode
from ssm_agent.ssm import UnifiedStateIndex


def test_unified_index_joint_upsert_masked_query_ema_and_persistence(tmp_path: Path) -> None:
    idx = UnifiedStateIndex(d_route=64)

    mem_vec = F.normalize(torch.tensor([1.0] + [0.0] * 63), dim=-1)
    skill_vec = F.normalize(torch.tensor([0.95, 0.31] + [0.0] * 62), dim=-1)
    other_vec = F.normalize(torch.tensor([0.0, 0.0, 1.0] + [0.0] * 61), dim=-1)

    idx.upsert_node(
        UnifiedIndexNode(
            node_id="mem:chk_1",
            node_kind=NodeKind.MEMORY_CHUNK,
            semantic_key=mem_vec,
            state_affinity_key=mem_vec,
            salience=0.8,
            created_step=1,
            target_id="chk_1",
        )
    )
    idx.upsert_node(
        UnifiedIndexNode(
            node_id="skill:sql_query",
            node_kind=NodeKind.TOOL_SKILL,
            semantic_key=skill_vec,
            state_affinity_key=other_vec,
            salience=1.0,
            created_step=0,
            target_id="sql_query",
        )
    )

    mem_hits = idx.query(mem_vec, mem_vec, node_kind=NodeKind.MEMORY_CHUNK, top_k=5)
    assert len(mem_hits) == 1
    assert mem_hits[0][0].target_id == "chk_1"

    skill_hits = idx.query(mem_vec, mem_vec, node_kind=NodeKind.TOOL_SKILL, top_k=5)
    assert len(skill_hits) == 1
    assert skill_hits[0][0].target_id == "sql_query"
    before_ctx = skill_hits[0][2]

    # EMA plasticity moves skill's state_affinity_key closer to mem_vec
    idx.update_skill_affinity_ema("sql_query", mem_vec, ema_rate=0.5)
    skill_hits_after = idx.query(mem_vec, mem_vec, node_kind=NodeKind.TOOL_SKILL, top_k=5)
    assert skill_hits_after[0][2] > before_ctx

    save_path = tmp_path / "unified.safetensors"
    idx.save(save_path)
    loaded = UnifiedStateIndex.load(save_path)
    assert loaded.size == 2
    assert loaded.get_skill_semantic_matrix(["sql_query"]).shape == (1, 64)
