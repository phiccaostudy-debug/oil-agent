"""Integration test for Needle-in-a-Stateful-Haystack exact pointer retrieval (TC-3.1)."""

from __future__ import annotations

from pathlib import Path

from ssm_agent.bridge.embedder import DeterministicHashEmbedder
from ssm_agent.core.types import EventType
from ssm_agent.memory import RawMemoryStore
from ssm_agent.ssm import PurePyTorchSelectiveSSM, SSMContextEngine, UnifiedStateIndex


def test_tc_3_1_needle_in_a_stateful_haystack_exact_retrieval(tmp_path: Path) -> None:
    """TC-3.1: Plant exact literals at event #15 out of 500 noisy events and recover verbatim."""
    store = RawMemoryStore(tmp_path)
    idx = UnifiedStateIndex(d_route=256)
    bb = PurePyTorchSelectiveSSM(d_model=256, d_state=64, num_layers=2)
    emb = DeterministicHashEmbedder(embedding_dim=384)
    engine = SSMContextEngine(raw_store=store, unified_index=idx, backbone=bb, embedder=emb, d_route=256)

    try:
        for i in range(500):
            if i == 15:
                msg = (
                    "Loaded production shard configuration from /opt/srv/shard_09/db.conf: "
                    "API_TIMEOUT_MS = 17389, max_pool=64"
                )
                ev = EventType.TOOL_OUTPUT
            else:
                msg = (
                    f"Telemetry sample #{i}: cache_hit_ratio=0.{80 + (i % 19)} "
                    f"worker_node=node_{i % 12} status=HEALTHY"
                )
                ev = EventType.SYSTEM_NOTE
            rec = store.append(msg, ev, step_id=f"step_{i}")
            engine.ingest(rec, msg)

        hits = engine.retrieve_on_demand(
            query="What is API_TIMEOUT_MS and the config path for shard_09?",
            anchor_hints=["API_TIMEOUT_MS", "/opt/srv/shard_09/db.conf", "17389"],
            top_k=3,
        )
        assert len(hits) >= 1
        combined_exact = "\n".join(h.exact_content for h in hits)
        assert "17389" in combined_exact
        assert "/opt/srv/shard_09/db.conf" in combined_exact
        assert all(h.verified_integrity for h in hits)
    finally:
        store.close()
