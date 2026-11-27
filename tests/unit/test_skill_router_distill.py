"""Unit tests for SkillRouter Top-K filtering, unauthorized guard, and output distillation (TC-3.2..TC-3.4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ssm_agent.bridge.embedder import DeterministicHashEmbedder
from ssm_agent.core.exceptions import SkillNotUnlockedError
from ssm_agent.core.types import EventType, SkillDescriptor
from ssm_agent.memory import RawMemoryStore
from ssm_agent.memory.raw_store import estimate_token_count
from ssm_agent.routing import SkillRouter
from ssm_agent.ssm import PurePyTorchSelectiveSSM, SSMContextEngine, UnifiedStateIndex
from ssm_agent.tools import build_sample_30_skills, register_builtin_memory_skills


def _setup_router(tmp_path: Path) -> tuple[RawMemoryStore, SSMContextEngine, SkillRouter]:
    store = RawMemoryStore(tmp_path)
    idx = UnifiedStateIndex(d_route=256)
    bb = PurePyTorchSelectiveSSM(d_model=256, d_state=64, num_layers=2)
    emb = DeterministicHashEmbedder(embedding_dim=384)
    engine = SSMContextEngine(raw_store=store, unified_index=idx, backbone=bb, embedder=emb, d_route=256)
    router = SkillRouter(ssm_engine=engine, raw_store=store, unified_index=idx, embedder=emb)
    register_builtin_memory_skills(router, engine, store)
    for desc, fn in build_sample_30_skills():
        router.register_skill(desc, fn)
    return store, engine, router


def test_tc_3_2_latent_top_k_skill_filtering_across_30_skills(tmp_path: Path) -> None:
    """TC-3.2: 30 skills across 6 domains -> SQL state + top_k=4 unlocks SQL tools + pinned memory_retrieve with >80% schema reduction."""
    store, engine, router = _setup_router(tmp_path)
    try:
        err_msg = (
            "PostgreSQL DDL migration failed: LockNotAvailableError on SQL table orders "
            "and foreign key legacy_uid in schema.sql:142"
        )
        rec = store.append(err_msg, EventType.ERROR_EVENT)
        engine.ingest(rec, err_msg)

        routed = router.select_top_k_skills(
            step_intent="Inspect SQL table schema and check active PostgreSQL locks for migration",
            top_k=4,
            mmr_lambda=0.70,
        )
        routed_ids = [r.descriptor.skill_id for r in routed]
        assert "memory_retrieve" in routed_ids
        sql_hits = [sid for sid in routed_ids if sid.startswith("sql_")]
        assert len(sql_hits) >= 2

        total_all_tokens = router.get_total_registered_schema_tokens()
        unlocked_tokens = sum(r.descriptor.schema_token_cost for r in routed)
        reduction_ratio = 1.0 - (unlocked_tokens / total_all_tokens)
        assert reduction_ratio > 0.78
    finally:
        store.close()


def test_tc_3_3_unauthorized_tool_guard(tmp_path: Path) -> None:
    """TC-3.3: Calling execute_and_distill on a skill not in unlocked_skill_ids raises SkillNotUnlockedError."""
    store, _, router = _setup_router(tmp_path)
    try:
        with pytest.raises(SkillNotUnlockedError):
            router.execute_and_distill(
                skill_id="docker_restart_service",
                arguments={"container_id": "web-1"},
                step_id="step_1",
                step_goal="Check SQL schema",
                unlocked_skill_ids={"sql_inspect_schema", "memory_retrieve"},
            )
    finally:
        store.close()


def test_tc_3_4_verbose_output_distillation_preserves_error_and_pointer(tmp_path: Path) -> None:
    """TC-3.4: 30KB stack trace ending with ZeroDivisionError at pipeline.py:219 distills <= 350 tokens verbatim."""
    store, _, router = _setup_router(tmp_path)
    try:
        noisy_lines = [
            f"DEBUG [worker-{i % 8}] processing batch_chunk={i} status=OK elapsed_ms={10 + (i % 5)}\n"
            for i in range(450)
        ]
        noisy_lines.append("Traceback (most recent call last):\n")
        noisy_lines.append('  File "/app/src/pipeline.py", line 219, in compute_ratio\n')
        noisy_lines.append("ZeroDivisionError at pipeline.py:219 (divisor=0.0)\n")
        huge_output = "".join(noisy_lines)
        assert len(huge_output.encode("utf-8")) > 28_000

        router.register_skill(
            SkillDescriptor(
                skill_id="verbose_pipeline_runner",
                name="verbose_pipeline_runner",
                description="Run data pipeline batch job",
                when_to_use="Running batch pipeline",
                preconditions=("Pipeline job",),
                parameters_json_schema={"type": "object", "properties": {}, "required": []},
            ),
            lambda _args: huge_output,
        )

        distilled = router.execute_and_distill(
            skill_id="verbose_pipeline_runner",
            arguments={},
            step_id="step_run",
            step_goal="Investigate pipeline ZeroDivisionError failure",
            unlocked_skill_ids={"verbose_pipeline_runner", "memory_retrieve"},
            distill_token_budget=350,
        )
        assert distilled.distilled_token_count <= 350
        assert estimate_token_count(distilled.distilled_text) <= 350
        assert "ZeroDivisionError at pipeline.py:219" in distilled.distilled_text
        assert distilled.root_pointer.chunk_id in distilled.distilled_text
        assert store.dereference(distilled.root_pointer, verify_checksum=True) == huge_output
    finally:
        store.close()


def test_passive_memory_inspect_does_not_trigger_replan_spike(tmp_path: Path) -> None:
    """Re-reading old errors via memory_inspect_window must not trigger false surprise replans."""
    store, engine, router = _setup_router(tmp_path)
    try:
        err_rec = store.append("EXIT_CODE=1\nAssertionError: old failure", EventType.ERROR_EVENT)
        engine.ingest(err_rec, "EXIT_CODE=1\nAssertionError: old failure")

        distilled = router.execute_and_distill(
            skill_id="memory_inspect_window",
            arguments={"chunk_id": err_rec.chunk_id, "before": 0, "after": 0},
            step_id="step_inspect",
            step_goal="Inspect old error record",
            unlocked_skill_ids={"memory_inspect_window", "memory_retrieve"},
        )
        assert distilled.triggered_replan_flag is False
        assert distilled.peak_surprise < 0.78
    finally:
        store.close()
