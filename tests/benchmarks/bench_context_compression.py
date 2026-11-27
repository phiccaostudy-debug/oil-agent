"""System benchmarks for Token Compression Ratio (BM-5.1) and Contrastive Calibration Uplift (BM-5.2)."""

from __future__ import annotations

import sys
from pathlib import Path

from ssm_agent.bridge.embedder import DeterministicHashEmbedder
from ssm_agent.core.types import EventType, SkillDescriptor
from ssm_agent.memory import RawMemoryStore
from ssm_agent.memory.raw_store import estimate_token_count
from ssm_agent.routing import SkillRouter
from ssm_agent.ssm import PurePyTorchSelectiveSSM, SSMContextEngine, UnifiedStateIndex
from ssm_agent.tools import build_sample_30_skills, register_builtin_memory_skills

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from calibrate_ssm_contrastive import run_contrastive_calibration  # noqa: E402


def test_bm_5_1_context_compression_and_exact_retrieval(tmp_path: Path) -> None:
    """BM-5.1: Over 50 tool steps (>120K raw tokens), SMCA reduces LLM prompt tokens >= 85% with 100% literal recall."""
    store = RawMemoryStore(tmp_path)
    idx = UnifiedStateIndex(d_route=256)
    bb = PurePyTorchSelectiveSSM(d_model=256, d_state=64, num_layers=2)
    emb = DeterministicHashEmbedder(embedding_dim=384)
    engine = SSMContextEngine(raw_store=store, unified_index=idx, backbone=bb, embedder=emb, d_route=256)
    router = SkillRouter(ssm_engine=engine, raw_store=store, unified_index=idx, embedder=emb)

    try:
        register_builtin_memory_skills(router, engine, store)
        for desc, fn in build_sample_30_skills():
            router.register_skill(desc, fn)

        planted_literals = [
            ("API_TIMEOUT_MS_0", "17389", "/opt/srv/shard_00/db.conf"),
            ("MAX_RETRY_BACKOFF_1", "48291", "C:\\srv\\prod\\cfg_01.yaml"),
            ("POOL_LIMIT_2", "99412", "/var/log/orders_02.log"),
            ("LOCK_WAIT_THRESHOLD_3", "31827", "schema_03.sql:142"),
            ("BATCH_EPSILON_4", "0.00004819273", "/etc/ssm/node_04.toml"),
            ("SHARD_PORT_5", "25439", "C:\\data\\shard_05.json"),
            ("TOKEN_CAP_6", "88310", "/app/worker/runner_06.py:88"),
            ("CACHE_TTL_SEC_7", "64920", "/srv/cache/redis_07.conf"),
            ("REPLICA_LAG_MS_8", "12904", "C:\\logs\\replica_08.log"),
            ("CHECKSUM_SALT_9", "775319", "/opt/keys/salt_09.env"),
        ]

        # Register a verbose benchmark emitter tool producing ~2,600 tokens per call
        current_payload: dict[str, str] = {"text": ""}
        router.register_skill(
            SkillDescriptor(
                skill_id="bench_verbose_emitter",
                name="bench_verbose_emitter",
                description="Emit verbose diagnostic telemetry block",
                when_to_use="Benchmark telemetry step",
                preconditions=("Benchmark",),
                parameters_json_schema={"type": "object", "properties": {}, "required": []},
            ),
            lambda _args: current_payload["text"],
        )

        goal = "Analyze 50-step telemetry stream and preserve exact configuration literals."
        g_rec = store.append(goal, EventType.USER_INPUT)
        engine.ingest(g_rec, goal)

        all_schema_tokens = router.get_total_registered_schema_tokens()
        cumulative_raw_tokens = 0
        baseline_prompt_tokens_per_step: list[int] = []
        smca_prompt_tokens_per_step: list[int] = []

        for step_i in range(50):
            noisy_lines = [
                f"TRACE step={step_i:02d} line={ln:03d} worker=w_{ln % 6} throughput={800 + ln} status=OK\n"
                for ln in range(180)
            ]
            if step_i % 5 == 0:
                key, val, path = planted_literals[step_i // 5]
                noisy_lines[90] = f"CRITICAL_PARAM {key}={val} path={path}\n"

            raw_out = "".join(noisy_lines)
            current_payload["text"] = raw_out
            raw_tok = estimate_token_count(raw_out)
            cumulative_raw_tokens += raw_tok

            briefing = engine.build_planner_context(goal, token_budget=800)
            routed = router.select_top_k_skills("Analyze telemetry step and inspect logs", top_k=5)
            unlocked_ids = {r.descriptor.skill_id for r in routed} | {"bench_verbose_emitter"}
            unlocked_schema_tok = sum(r.descriptor.schema_token_cost for r in routed)

            distilled = router.execute_and_distill(
                skill_id="bench_verbose_emitter",
                arguments={},
                step_id=f"step_{step_i}",
                step_goal="Analyze telemetry step",
                unlocked_skill_ids=unlocked_ids,
                distill_token_budget=350,
            )

            # Context-stuffing baseline sends all cumulative raw history + all 33 tool schemas
            baseline_prompt_tokens_per_step.append(cumulative_raw_tokens + all_schema_tokens)
            # SMCA sends bounded Planner briefing + Top-K schemas + distilled output
            smca_prompt_tokens_per_step.append(
                briefing.token_estimate + unlocked_schema_tok + distilled.distilled_token_count
            )

        assert cumulative_raw_tokens > 120_000
        avg_baseline = sum(baseline_prompt_tokens_per_step) / len(baseline_prompt_tokens_per_step)
        avg_smca = sum(smca_prompt_tokens_per_step) / len(smca_prompt_tokens_per_step)
        compression_ratio = 1.0 - (avg_smca / avg_baseline)
        assert compression_ratio >= 0.85

        # Verify 100% exact literal recovery on all 10 planted needles
        for key, val, path in planted_literals:
            hits = engine.retrieve_on_demand(
                query=f"Exact value of {key} and path {path}",
                anchor_hints=[key, val, path],
                top_k=3,
            )
            combined = "\n".join(h.exact_content for h in hits)
            assert val in combined
            assert path in combined
            assert all(h.verified_integrity for h in hits)
    finally:
        store.close()


def test_bm_5_2_contrastive_calibration_uplift(tmp_path: Path) -> None:
    """BM-5.2: Contrastive InfoNCE calibration produces statistically clear Recall@5 uplift."""
    ckpt = tmp_path / "calibrated.safetensors"
    metrics = run_contrastive_calibration(
        num_trajectories=120,
        epochs=6,
        checkpoint_out=ckpt,
        seed=42,
    )
    assert ckpt.exists()
    assert metrics["post_skill_recall_at_5"] > metrics["pre_skill_recall_at_5"] + 0.15
    assert metrics["post_mem_acc"] >= metrics["pre_mem_acc"]
