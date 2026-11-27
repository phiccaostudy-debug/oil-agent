"""End-to-end closed-loop demo for SSM-Mediated Cognitive Agent (SMCA)."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any

from ssm_agent.agents import (
    AgentOrchestrator,
    GeminiLLMClient,
    OpenAICompatibleLLMClient,
    ScriptedDemoLLMClient,
)
from ssm_agent.bridge.embedder import build_embedder
from ssm_agent.core.config import AppConfig
from ssm_agent.core.types import SkillDescriptor
from ssm_agent.memory import RawMemoryStore
from ssm_agent.memory.raw_store import estimate_token_count
from ssm_agent.routing import SkillRouter
from ssm_agent.ssm import PurePyTorchSelectiveSSM, SSMContextEngine, UnifiedStateIndex
from ssm_agent.tools import build_sample_30_skills, register_builtin_memory_skills


def run_demo(
    storage_dir: Path | None = None,
    provider: str | None = None,
    api_base: str | None = None,
    model: str | None = None,
    api_key: str = "ollama",
    gemini_key: str | None = None,
) -> int:
    cfg = AppConfig.from_yaml(Path("configs/default_mvp.yaml"))
    tmp_ctx = None
    if storage_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="smca_demo_")
        work_dir = Path(tmp_ctx.name)
    else:
        work_dir = storage_dir
        work_dir.mkdir(parents=True, exist_ok=True)

    store = RawMemoryStore(
        storage_dir=work_dir,
        log_filename=cfg.memory.log_filename,
        catalog_filename=cfg.memory.catalog_filename,
    )
    try:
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

        # Load calibrated checkpoint BEFORE registering skills if available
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
                def _stateful_dry_run(args: dict[str, Any]) -> str:
                    if migration_state["concurrent_index_applied"]:
                        return (
                            f"Dry-run migration {args.get('migration_id', 'rev_042')} PASSED: "
                            "idx_orders_uid already valid, 0 blocking locks on users."
                        )
                    return verbose_dry_run

                router.register_skill(desc, _stateful_dry_run)
            elif desc.skill_id == "sql_apply_concurrent_index":
                def _stateful_apply_index(args: dict[str, Any]) -> str:
                    migration_state["concurrent_index_applied"] = True
                    return (
                        f"CREATE INDEX CONCURRENTLY {args.get('index_name', 'idx_orders_uid')} "
                        f"ON {args.get('table_name', 'orders')}(legacy_uid) succeeded in 412ms "
                        "without blocking writes on users."
                    )

                router.register_skill(desc, _stateful_apply_index)
            else:
                router.register_skill(desc, fn)

        resolved_gemini_key = gemini_key or os.environ.get("GEMINI_API_KEY")
        chosen_provider = provider
        if chosen_provider is None:
            if resolved_gemini_key:
                chosen_provider = "gemini"
            elif api_base and model:
                chosen_provider = "openai"
            else:
                chosen_provider = "offline"

        if chosen_provider == "gemini":
            if not resolved_gemini_key:
                raise ValueError("Gemini provider selected but no --gemini-key or GEMINI_API_KEY provided.")
            llm_client: Any = GeminiLLMClient(
                api_key=resolved_gemini_key,
                model=model or "gemini-3.5-flash-lite",
            )
        elif chosen_provider == "openai":
            llm_client = OpenAICompatibleLLMClient(
                model=model or "gpt-4o-mini",
                api_key=api_key,
                base_url=api_base,
            )
        else:
            llm_client = ScriptedDemoLLMClient()

        orch = AgentOrchestrator(
            raw_store=store,
            ssm_engine=engine,
            skill_router=router,
            planner_llm=llm_client,
            executor_llm=llm_client,
            max_replans_per_turn=cfg.orchestrator.max_replans_per_turn,
            max_tool_calls_per_step=cfg.orchestrator.max_tool_calls_per_step,
            planner_token_budget=cfg.orchestrator.planner_token_budget,
        )

        goal = "Safely run migration rev_042 on SQL table orders without locking writes on users."
        result = orch.run_turn(goal)

        raw_log_bytes = (work_dir / cfg.memory.log_filename).stat().st_size
        final_briefing = engine.build_planner_context(goal, token_budget=cfg.orchestrator.planner_token_budget)

        print(f"=== SMCA Closed-Loop Demo Result (provider={chosen_provider}) ===")
        print(f"Total Registered Skills : {len(router._descriptors)} ({router.get_total_registered_schema_tokens()} schema tokens)")
        print(f"Plans Executed          : {len(result.executed_plans)} (replan_count={result.replan_count})")
        print(f"Steps Executed          : {len(result.step_outcomes)}")
        for o in result.step_outcomes:
            print(f"  - {o.step_id} [{o.status}] skills={list(o.invoked_skills)} max_surprise={o.max_surprise_observed:.3f}")
        print(f"Final SSM Step          : {result.final_ssm_step}")
        print(f"RawMemoryStore Size     : {raw_log_bytes} bytes (~{estimate_token_count(verbose_dry_run)} tokens in dry-run output alone)")
        print(f"Planner Briefing Tokens : {final_briefing.token_estimate} tokens (budget={cfg.orchestrator.planner_token_budget})")
        if isinstance(llm_client, GeminiLLMClient):
            print(
                f"Gemini Stats            : model={llm_client.active_model} "
                f"endpoint={llm_client.active_endpoint} calls={llm_client.total_calls} "
                f"usage={llm_client.usage_metadata}"
            )
        print(f"Final Response:\n{result.final_response}")
        return 0
    finally:
        store.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SMCA closed-loop end-to-end demo.")
    parser.add_argument("--storage-dir", type=Path, default=None)
    parser.add_argument("--provider", choices=["offline", "gemini", "openai"], default=None)
    parser.add_argument("--api-base", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--api-key", type=str, default="ollama")
    parser.add_argument("--gemini-key", type=str, default=None)
    args = parser.parse_args()
    raise SystemExit(
        run_demo(
            storage_dir=args.storage_dir,
            provider=args.provider,
            api_base=args.api_base,
            model=args.model,
            api_key=args.api_key,
            gemini_key=args.gemini_key,
        )
    )


if __name__ == "__main__":
    main()
