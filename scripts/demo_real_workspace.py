"""End-to-end real workspace bugfix demo supporting --provider mock and --provider gemini."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from ssm_agent.agents import AgentOrchestrator, GeminiLLMClient
from ssm_agent.bridge.embedder import build_embedder
from ssm_agent.core.config import AppConfig
from ssm_agent.core.types import (
    ExecutionPlan,
    ExecutorAction,
    PlanStep,
    StepExecutionOutcome,
)
from ssm_agent.memory import RawMemoryStore
from ssm_agent.routing import SkillRouter
from ssm_agent.ssm import PurePyTorchSelectiveSSM, SSMContextEngine, UnifiedStateIndex
from ssm_agent.tools import build_real_workspace_skills, register_builtin_memory_skills


def _scaffold_buggy_project(project_dir: Path) -> None:
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "calculator.py").write_text(
        '"""Simple billing calculator module."""\n\n'
        "def compute_net_price(unit_price: float, quantity: int, discount_pct: float = 0.0) -> float:\n"
        "    if unit_price < 0 or quantity < 0:\n"
        '        raise ValueError("unit_price and quantity must be non-negative")\n'
        "    gross = unit_price * quantity\n"
        "    # BUG: adds discount instead of subtracting\n"
        "    return round(gross * (1.0 + discount_pct / 100.0), 2)\n",
        encoding="utf-8",
    )
    (project_dir / "test_calculator.py").write_text(
        "import pytest\n"
        "from calculator import compute_net_price\n\n\n"
        "def test_no_discount() -> None:\n"
        "    assert compute_net_price(25.0, 4, 0.0) == 100.0\n\n\n"
        "def test_twenty_percent_discount() -> None:\n"
        "    assert compute_net_price(50.0, 2, 20.0) == 80.0\n\n\n"
        "def test_invalid_negative_price() -> None:\n"
        "    with pytest.raises(ValueError):\n"
        "        compute_net_price(-5.0, 1, 0.0)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=str(project_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "demo@smca.local"], cwd=str(project_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "SMCA Demo"], cwd=str(project_dir), check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=str(project_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init buggy calculator"], cwd=str(project_dir), check=True, capture_output=True)


class MockWorkspaceBugfixLLMClient:
    """Deterministic mock LLM demonstrating real pytest diagnosis -> read -> patch -> re-test."""

    def __init__(self) -> None:
        self._plan_calls = 0

    def generate_plan(
        self,
        system_prompt: str,
        user_goal: str,
        briefing_xml: str,
        capability_domains: Sequence[str],
    ) -> ExecutionPlan:
        self._plan_calls += 1
        if self._plan_calls == 1:
            return ExecutionPlan(
                plan_id="plan_ws_1",
                rationale_summary="Run pytest first to diagnose failing tests.",
                steps=[
                    PlanStep(
                        step_id="step_diagnose",
                        intent="Run pytest on test_calculator.py to detect failing assertions",
                        expected_outcome="Capture failing test name and traceback",
                        anchor_hints=["test_calculator.py"],
                    ),
                ],
            )
        return ExecutionPlan(
            plan_id="plan_ws_2",
            rationale_summary="Read calculator.py, fix discount sign bug with fs_write_patch, verify git diff & pytest.",
            steps=[
                PlanStep(
                    step_id="step_read_and_patch",
                    intent="Read calculator.py source code and patch the bug using fs_write_patch",
                    expected_outcome="Bug in compute_net_price fixed",
                    anchor_hints=["calculator.py", "compute_net_price"],
                ),
                PlanStep(
                    step_id="step_verify",
                    intent="Check git status diff and re-run pytest on test_calculator.py to confirm 100% pass",
                    expected_outcome="All tests pass with EXIT_CODE=0",
                    anchor_hints=["test_calculator.py"],
                ),
            ],
        )

    def decide_executor_action(
        self,
        system_prompt: str,
        step: PlanStep,
        plan_header: str,
        unlocked_tool_schemas: Sequence[dict[str, Any]],
        scratchpad: Sequence[dict[str, Any]],
    ) -> ExecutorAction:
        called = [item.get("tool") for item in scratchpad if item.get("kind") == "observation"]

        if step.step_id == "step_diagnose":
            if "run_pytest_target" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="run_pytest_target",
                    arguments={"target": "test_calculator.py"},
                )
            last_obs = scratchpad[-1]["content"] if scratchpad else ""
            if "EXIT_CODE=0" not in last_obs:
                return ExecutorAction(
                    action_type="NEEDS_REPLAN",
                    summary="Failing test detected in test_calculator.py; replanning to inspect and patch calculator.py.",
                )
            return ExecutorAction(action_type="COMPLETE_STEP", summary="Pytest passed cleanly.")

        if step.step_id == "step_read_and_patch":
            if "fs_read_file" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="fs_read_file",
                    arguments={"path": "calculator.py", "start_line": 1, "end_line": 50},
                )
            if "fs_write_patch" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="fs_write_patch",
                    arguments={
                        "path": "calculator.py",
                        "old_text": "    # BUG: adds discount instead of subtracting\n    return round(gross * (1.0 + discount_pct / 100.0), 2)",
                        "new_text": "    return round(gross * (1.0 - discount_pct / 100.0), 2)",
                    },
                )
            return ExecutorAction(
                action_type="COMPLETE_STEP",
                summary="Patched calculator.py compute_net_price to subtract discount_pct.",
            )

        if step.step_id == "step_verify":
            if "git_status_diff" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="git_status_diff",
                    arguments={"include_diff": True},
                )
            if "run_pytest_target" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="run_pytest_target",
                    arguments={"target": "test_calculator.py"},
                )
            last_obs = scratchpad[-1]["content"] if scratchpad else ""
            if "EXIT_CODE=0" in last_obs:
                return ExecutorAction(
                    action_type="COMPLETE_STEP",
                    summary="Verified git diff and confirmed pytest EXIT_CODE=0 (3 passed).",
                )
            return ExecutorAction(action_type="BLOCKED", summary=f"Pytest still failing: {last_obs}")

        return ExecutorAction(action_type="COMPLETE_STEP", summary=f"Completed {step.step_id}")

    def synthesize_final_response(
        self,
        user_input: str,
        briefing_xml: str,
        step_outcomes: Sequence[StepExecutionOutcome],
    ) -> str:
        lines = [f"Goal: {user_input}"]
        for o in step_outcomes:
            lines.append(f"- {o.step_id} [{o.status}] tools={list(o.invoked_skills)}: {o.executor_summary}")
        return "\n".join(lines)


def run_demo(
    provider: str = "mock",
    gemini_key: str | None = None,
    model: str | None = None,
    workspace_dir: Path | None = None,
) -> int:
    cfg = AppConfig.from_yaml(Path("configs/default_mvp.yaml"))
    tmp_ctx = None
    if workspace_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="smca_real_ws_")
        base_dir = Path(tmp_ctx.name)
    else:
        base_dir = workspace_dir
        base_dir.mkdir(parents=True, exist_ok=True)

    project_dir = base_dir / "mini_project"
    memory_dir = base_dir / "smca_memory"
    _scaffold_buggy_project(project_dir)

    store = RawMemoryStore(memory_dir)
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
        )
        router = SkillRouter(
            ssm_engine=engine,
            raw_store=store,
            unified_index=idx,
            embedder=embedder,
            replan_surprise_threshold=cfg.routing.replan_surprise_threshold,
        )
        register_builtin_memory_skills(router, engine, store)
        for desc, fn in build_real_workspace_skills(project_dir):
            router.register_skill(desc, fn)

        if provider == "gemini":
            resolved_key = gemini_key or os.environ.get("GEMINI_API_KEY", "").strip()
            if not resolved_key:
                raise SystemExit("ERROR: --provider gemini requires --gemini-key or GEMINI_API_KEY.")
            llm_client: Any = GeminiLLMClient(
                api_key=resolved_key,
                model=model or "gemini-3.5-flash-lite",
            )
        else:
            llm_client = MockWorkspaceBugfixLLMClient()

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

        goal = (
            "Chạy pytest để tìm lỗi, đọc mã nguồn, sửa bug bằng fs_write_patch, "
            "và chạy lại pytest để xác nhận pass 100%."
        )
        result = orch.run_turn(goal)

        # Independent verification directly against real project_dir
        verify_proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )

        final_briefing = engine.build_planner_context(goal, token_budget=cfg.orchestrator.planner_token_budget)

        print(f"=== SMCA Real Workspace Demo (provider={provider}) ===")
        print(f"Workspace Dir           : {project_dir}")
        print(f"Registered Skills       : {len(router._descriptors)} ({router.get_total_registered_schema_tokens()} schema tokens)")
        print(f"Plans Executed          : {len(result.executed_plans)} (replan_count={result.replan_count})")
        for o in result.step_outcomes:
            print(f"  - {o.step_id} [{o.status}] skills={list(o.invoked_skills)} max_surprise={o.max_surprise_observed:.3f}")
        print(f"Planner Briefing Tokens : {final_briefing.token_estimate} / {cfg.orchestrator.planner_token_budget}")
        if isinstance(llm_client, GeminiLLMClient):
            print(f"Gemini Token Usage      : {llm_client.usage_metadata} ({llm_client.total_calls} calls, model={llm_client.active_model})")
        print(f"Independent Pytest Exit : {verify_proc.returncode} ({verify_proc.stdout.strip()})")
        print(f"Final Response:\n{result.final_response}")

        return 0 if verify_proc.returncode == 0 else 1
    finally:
        store.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SMCA Phase 6 Real Workspace bugfix demo.")
    parser.add_argument("--provider", choices=["mock", "gemini"], default="mock")
    parser.add_argument("--gemini-key", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--workspace-dir", type=Path, default=None)
    args = parser.parse_args()
    raise SystemExit(
        run_demo(
            provider=args.provider,
            gemini_key=args.gemini_key,
            model=args.model,
            workspace_dir=args.workspace_dir,
        )
    )


if __name__ == "__main__":
    main()
