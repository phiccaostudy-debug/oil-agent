"""Live end-to-end verification of SMCA with Gemini API (Scenario A + Scenario B)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from ssm_agent.agents import AgentOrchestrator, GeminiLLMClient
from ssm_agent.bridge.embedder import build_embedder
from ssm_agent.core.config import AppConfig
from ssm_agent.core.types import EventType
from ssm_agent.memory import RawMemoryStore
from ssm_agent.memory.raw_store import estimate_token_count
from ssm_agent.routing import SkillRouter
from ssm_agent.ssm import PurePyTorchSelectiveSSM, SSMContextEngine, UnifiedStateIndex
from ssm_agent.tools import build_sample_30_skills, register_builtin_memory_skills


def _build_live_stack(work_dir: Path, cfg: AppConfig, gemini_client: GeminiLLMClient):
    store = RawMemoryStore(
        storage_dir=work_dir,
        log_filename=cfg.memory.log_filename,
        catalog_filename=cfg.memory.catalog_filename,
    )
    idx = UnifiedStateIndex(d_route=cfg.ssm.d_route)
    backbone = PurePyTorchSelectiveSSM(
        d_model=cfg.ssm.d_model,
        d_state=cfg.ssm.d_state,
        num_layers=cfg.ssm.num_layers,
    )
    embedder = build_embedder(cfg.embedder)
    engine = SSMContextEngine(
        raw_store=store,
        unified_index=idx,
        backbone=backbone,
        embedder=embedder,
        d_route=cfg.ssm.d_route,
        max_sketch_entries=cfg.ssm.max_sketch_entries,
        sketch_prune_threshold=cfg.ssm.sketch_prune_threshold,
    )
    ckpt_path = Path("checkpoints/calibrated_ssm.safetensors")
    if ckpt_path.exists():
        engine.load_checkpoint(ckpt_path)

    router = SkillRouter(
        ssm_engine=engine,
        raw_store=store,
        unified_index=idx,
        embedder=embedder,
        replan_surprise_threshold=cfg.routing.replan_surprise_threshold,
    )
    register_builtin_memory_skills(router, engine, store)
    return store, engine, router


def run_scenario_a(api_key: str, cfg: AppConfig) -> None:
    print("\n================ SCENARIO A: SQL Migration + Distillation + Re-plan ================")
    gemini = GeminiLLMClient(api_key=api_key, model="gemini-3.5-flash-lite")
    with tempfile.TemporaryDirectory(prefix="smca_live_a_") as tmp_dir:
        work_dir = Path(tmp_dir)
        store, engine, router = _build_live_stack(work_dir, cfg, gemini)
        try:
            migration_state = {"concurrent_index_applied": False}
            verbose_lines = [
                f"DEBUG [alembic.runtime.migration] checking partition_{i:03d} lock_wait_ms={2 + (i % 9)}\n"
                for i in range(280)
            ]
            verbose_lines.append(
                "FATAL: LockNotAvailableError on idx_orders_uid referencing schema.sql:142 (legacy_uid -> users.id)\n"
            )
            verbose_dry_run = "".join(verbose_lines)

            for desc, fn in build_sample_30_skills():
                if desc.skill_id == "sql_dry_run_migration":
                    def _dry_run(args: dict[str, Any]) -> str:
                        if migration_state["concurrent_index_applied"]:
                            return (
                                f"Dry-run migration {args.get('migration_id', 'rev_042')} PASSED: "
                                "idx_orders_uid already valid, 0 blocking locks on users."
                            )
                        return verbose_dry_run

                    router.register_skill(desc, _dry_run)
                elif desc.skill_id == "sql_apply_concurrent_index":
                    def _apply(args: dict[str, Any]) -> str:
                        migration_state["concurrent_index_applied"] = True
                        return (
                            f"CREATE INDEX CONCURRENTLY {args.get('index_name', 'idx_orders_uid')} "
                            f"ON {args.get('table_name', 'orders')}(legacy_uid) succeeded in 412ms "
                            "without blocking writes on users."
                        )

                    router.register_skill(desc, _apply)
                else:
                    router.register_skill(desc, fn)

            orch = AgentOrchestrator(
                raw_store=store,
                ssm_engine=engine,
                skill_router=router,
                planner_llm=gemini,
                executor_llm=gemini,
                max_replans_per_turn=cfg.orchestrator.max_replans_per_turn,
                max_tool_calls_per_step=cfg.orchestrator.max_tool_calls_per_step,
                planner_token_budget=cfg.orchestrator.planner_token_budget,
            )
            goal = "Safely run migration rev_042 on SQL table orders without locking writes on users."
            result = orch.run_turn(goal)

            print(f"Active Gemini Model     : {gemini.active_model}")
            print(f"Active Endpoint         : {gemini.active_endpoint}")
            print(f"Total Registered Skills : {len(router._descriptors)} ({router.get_total_registered_schema_tokens()} schema tokens)")
            print(f"Plans Executed          : {len(result.executed_plans)} (replan_count={result.replan_count})")
            for p_idx, plan in enumerate(result.executed_plans, start=1):
                print(f"  Plan #{p_idx} ({plan.plan_id}): {plan.rationale_summary}")
                for st in plan.steps:
                    print(f"    - {st.step_id}: {st.intent}")
            print("Step Outcomes:")
            for o in result.step_outcomes:
                print(
                    f"  - {o.step_id} [{o.status}] invoked={list(o.invoked_skills)} "
                    f"max_surprise={o.max_surprise_observed:.3f}"
                )
            print(f"Raw Dry-Run Log Size    : ~{estimate_token_count(verbose_dry_run)} tokens")
            print(f"Gemini Token Usage      : {gemini.usage_metadata} across {gemini.total_calls} LLM calls")
            print(f"Final Synthesis:\n{result.final_response}")
        finally:
            store.close()


def run_scenario_b(api_key: str, cfg: AppConfig) -> None:
    print("\n================ SCENARIO B: Vietnamese Lossless Needle-in-a-Haystack ================")
    gemini = GeminiLLMClient(api_key=api_key, model="gemini-3.5-flash-lite")
    with tempfile.TemporaryDirectory(prefix="smca_live_b_") as tmp_dir:
        work_dir = Path(tmp_dir)
        store, engine, router = _build_live_stack(work_dir, cfg, gemini)
        try:
            for desc, fn in build_sample_30_skills():
                router.register_skill(desc, fn)

            # Ingest 100 telemetry records + 1 critical billing config needle
            for i in range(100):
                if i == 17:
                    msg = (
                        "Loaded billing configuration from C:\\prod\\billing\\gateway_v4.toml: "
                        "PAYMENT_GATEWAY_FEE_BPS = 37.5, WEBHOOK_RETRY_MS = 14850"
                    )
                    ev = EventType.TOOL_OUTPUT
                else:
                    msg = f"Billing worker telemetry #{i}: queue_depth={i % 5} latency_ms={11 + (i % 9)} status=OK"
                    ev = EventType.SYSTEM_NOTE
                rec = store.append(msg, ev, step_id=f"ingest_{i}")
                engine.ingest(rec, msg)

            orch = AgentOrchestrator(
                raw_store=store,
                ssm_engine=engine,
                skill_router=router,
                planner_llm=gemini,
                executor_llm=gemini,
                max_replans_per_turn=2,
                max_tool_calls_per_step=5,
                planner_token_budget=cfg.orchestrator.planner_token_budget,
            )

            query = (
                "Chỉ dùng công cụ tra cứu bộ nhớ hệ thống (memory_retrieve, không quét file trên ổ đĩa), "
                "hãy tra cứu chính xác giá trị PAYMENT_GATEWAY_FEE_BPS, WEBHOOK_RETRY_MS "
                "và đường dẫn file cấu hình thanh toán từ bộ nhớ hệ thống rồi trả lời ngắn gọn bằng tiếng Việt."
            )
            result = orch.run_turn(query)

            print(f"Active Gemini Model     : {gemini.active_model}")
            print(f"Gemini Token Usage      : {gemini.usage_metadata} across {gemini.total_calls} LLM calls")
            for o in result.step_outcomes:
                print(f"  - {o.step_id} [{o.status}] invoked={list(o.invoked_skills)}")
            print(f"Final Vietnamese Response:\n{result.final_response}")

            resp_text = result.final_response
            assert "37.5" in resp_text, f"Missing '37.5' in response: {resp_text}"
            assert "14850" in resp_text, f"Missing '14850' in response: {resp_text}"
            assert "gateway_v4.toml" in resp_text, f"Missing 'gateway_v4.toml' in response: {resp_text}"
            print("Scenario B Assertions   : PASSED (exact 37.5, 14850, gateway_v4.toml verified!)")
        finally:
            store.close()


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ERROR: GEMINI_API_KEY environment variable is not set.")

    cfg = AppConfig.from_yaml(Path("configs/default_mvp.yaml"))
    run_scenario_a(api_key, cfg)
    run_scenario_b(api_key, cfg)
    print("\nALL LIVE GEMINI END-TO-END SCENARIOS PASSED!")


if __name__ == "__main__":
    main()
