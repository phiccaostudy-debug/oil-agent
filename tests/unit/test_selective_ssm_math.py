"""Unit tests for Selective SSM math, O(1) latency, salience gating, and checkpointing (TC-2.1..TC-2.4)."""

from __future__ import annotations

import re
import time
from pathlib import Path

import torch

from ssm_agent.bridge.embedder import DeterministicHashEmbedder
from ssm_agent.core.types import EventType
from ssm_agent.memory import RawMemoryStore
from ssm_agent.ssm import PurePyTorchSelectiveSSM, SSMContextEngine, UnifiedStateIndex


def _build_engine(tmp_path: Path) -> tuple[RawMemoryStore, UnifiedStateIndex, SSMContextEngine]:
    store = RawMemoryStore(tmp_path)
    idx = UnifiedStateIndex(d_route=256)
    backbone = PurePyTorchSelectiveSSM(d_model=256, d_state=64, num_layers=2)
    embedder = DeterministicHashEmbedder(embedding_dim=384)
    engine = SSMContextEngine(
        raw_store=store,
        unified_index=idx,
        backbone=backbone,
        embedder=embedder,
        d_route=256,
    )
    return store, idx, engine


def test_tc_2_1_o1_recurrence_latency_and_numerical_stability(tmp_path: Path) -> None:
    """TC-2.1: 2,000 sequential events keep O(1) latency and zero NaN/Inf in layer_states."""
    store, _, engine = _build_engine(tmp_path)
    try:
        early_times: list[float] = []
        late_times: list[float] = []

        for i in range(2000):
            text = f"Step {i}: service worker heartbeat latency_ms={10 + (i % 7)} status=OK"
            rec = store.append(text, EventType.SYSTEM_NOTE)
            t0 = time.perf_counter()
            state, _, _ = engine.ingest(rec, text)
            dt = time.perf_counter() - t0
            if 10 <= i < 60:
                early_times.append(dt)
            elif i >= 1950:
                late_times.append(dt)

        assert state.step == 2000
        assert torch.isfinite(state.layer_states).all()
        mean_early = sum(early_times) / len(early_times)
        mean_late = sum(late_times) / len(late_times)
        # Allow generous OS jitter tolerance while proving absence of quadratic blowup
        assert mean_late < max(mean_early * 2.5, 0.02)
    finally:
        store.close()


def test_tc_2_2_selective_gate_salience_spikes_on_novel_error(tmp_path: Path) -> None:
    """TC-2.2: 20 identical heartbeat logs followed by 1 novel ERROR_EVENT spikes salience & surprise >= 2.0x."""
    store, _, engine = _build_engine(tmp_path)
    try:
        hb_saliences: list[float] = []
        hb_surprises: list[float] = []
        hb_text = "Worker heartbeat OK queue_depth=0 cpu_load=0.12"
        for _ in range(20):
            rec = store.append(hb_text, EventType.SYSTEM_NOTE)
            _, sal, surp = engine.ingest(rec, hb_text)
            hb_saliences.append(sal)
            hb_surprises.append(surp)

        err_text = (
            "CRITICAL LockNotAvailableError on idx_orders_uid during migration of schema.sql:142 "
            "at 10.0.4.21:5432"
        )
        err_rec = store.append(err_text, EventType.ERROR_EVENT)
        _, err_sal, err_surp = engine.ingest(err_rec, err_text)

        avg_hb_sal = sum(hb_saliences[5:]) / len(hb_saliences[5:])
        avg_hb_surp = sum(hb_surprises[5:]) / len(hb_surprises[5:])
        assert err_sal >= 2.0 * avg_hb_sal
        assert err_surp >= 2.0 * avg_hb_surp
    finally:
        store.close()


def test_tc_2_3_bounded_planner_context_with_valid_pointers(tmp_path: Path) -> None:
    """TC-2.3: After 500KB of history, build_planner_context(token_budget=800) stays <= 800 tokens with valid ptrs."""
    store, _, engine = _build_engine(tmp_path)
    try:
        goal_rec = store.append(
            "Migrate table orders without locking users table.",
            EventType.USER_INPUT,
        )
        engine.ingest(goal_rec, "Migrate table orders without locking users table.")

        total_bytes = 0
        idx = 0
        while total_bytes < 512_000:
            idx += 1
            msg = (
                f"Batch log #{idx}: processing partition_id={idx % 64} rows=5000 "
                f"checksum=abc{idx:05d} latency_ms={15 + (idx % 10)} "
                + ("x" * 900)
            )
            ev = EventType.ERROR_EVENT if idx % 150 == 0 else EventType.TOOL_OUTPUT
            rec = store.append(msg, ev)
            engine.ingest(rec, msg)
            total_bytes += len(msg.encode("utf-8"))

        briefing = engine.build_planner_context(
            active_user_goal="Migrate table orders without locking users table.",
            token_budget=800,
        )
        assert briefing.token_estimate <= 800
        assert "<ssm_state_briefing" in briefing.rendered_xml
        ptr_ids = re.findall(r"\[ptr:(chk_\d+_[0-9a-f]+)@", briefing.rendered_xml)
        assert len(ptr_ids) >= 1
        for cid in ptr_ids:
            assert store.get_record(cid) is not None
    finally:
        store.close()


def test_tc_2_4_checkpoint_determinism(tmp_path: Path) -> None:
    """TC-2.4: Saving and reloading checkpoint yields identical layer_states (< 1e-6 Linf) on next step."""
    store1, _, engine1 = _build_engine(tmp_path)
    try:
        for i in range(12):
            txt = f"Event #{i}: analyzing shard_{i}.sql with timeout={100 + i}"
            rec = store1.append(txt, EventType.TOOL_OUTPUT)
            engine1.ingest(rec, txt)

        ckpt_path = tmp_path / "ssm_ckpt.safetensors"
        engine1.save_checkpoint(ckpt_path)

        # Fresh engine loading same store + index + checkpoint
        idx2 = UnifiedStateIndex(d_route=256)
        bb2 = PurePyTorchSelectiveSSM(d_model=256, d_state=64, num_layers=2)
        emb2 = DeterministicHashEmbedder(embedding_dim=384)
        engine2 = SSMContextEngine(
            raw_store=store1,
            unified_index=idx2,
            backbone=bb2,
            embedder=emb2,
            d_route=256,
        )
        engine2.load_checkpoint(ckpt_path)

        next_text = "Post-checkpoint event: ConnectionResetError at worker_pool.py:88"
        next_rec = store1.append(next_text, EventType.ERROR_EVENT)
        # Note: use the exact same MemoryRecord on both engines
        st1, _, _ = engine1.ingest(next_rec, next_text)
        st2, _, _ = engine2.ingest(next_rec, next_text)

        linf_err = float((st1.layer_states - st2.layer_states).abs().max().item())
        assert linf_err < 1e-6
    finally:
        store1.close()
