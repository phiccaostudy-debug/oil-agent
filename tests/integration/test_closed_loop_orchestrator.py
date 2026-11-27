"""Integration tests for closed-loop AgentOrchestrator (TC-4.1 & TC-4.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from ssm_agent.agents import AgentOrchestrator
from ssm_agent.bridge.embedder import DeterministicHashEmbedder
from ssm_agent.core.types import (
    ExecutionPlan,
    ExecutorAction,
    PlanStep,
    SkillDescriptor,
    StepExecutionOutcome,
)
from ssm_agent.memory import RawMemoryStore
from ssm_agent.routing import SkillRouter
from ssm_agent.ssm import PurePyTorchSelectiveSSM, SSMContextEngine, UnifiedStateIndex
from ssm_agent.tools import build_sample_30_skills, register_builtin_memory_skills


class _SpyMockLLM:
    """Mock LLM that records every context passed to Planner and Executor to assert strict isolation."""

    def __init__(self, trigger_replan_on_step2: bool = False) -> None:
        self.planner_briefings: list[str] = []
        self.planner_domains: list[list[str]] = []
        self.executor_unlocked_sets: list[set[str]] = []
        self.executor_observations: list[str] = []
        self.trigger_replan_on_step2 = trigger_replan_on_step2
        self._plan_idx = 0

    def generate_plan(
        self,
        system_prompt: str,
        user_goal: str,
        briefing_xml: str,
        capability_domains: Sequence[str],
    ) -> ExecutionPlan:
        self.planner_briefings.append(briefing_xml)
        self.planner_domains.append(list(capability_domains))
        self._plan_idx += 1

        if self.trigger_replan_on_step2 and self._plan_idx == 1:
            return ExecutionPlan(
                plan_id="plan_init",
                rationale_summary="Initial 4-step plan",
                steps=[
                    PlanStep(step_id="s1", intent="Check SQL table schema", expected_outcome="Schema OK"),
                    PlanStep(step_id="s2", intent="Run risky migration probe", expected_outcome="Probe OK"),
                    PlanStep(step_id="s3", intent="Apply index", expected_outcome="Done"),
                    PlanStep(step_id="s4", intent="Verify table", expected_outcome="Verified"),
                ],
            )
        if self.trigger_replan_on_step2 and self._plan_idx == 2:
            return ExecutionPlan(
                plan_id="plan_recovery",
                rationale_summary="Recovery plan after surprise spike",
                steps=[
                    PlanStep(
                        step_id="s_rec_1",
                        intent="Apply non-blocking SQL CONCURRENTLY index",
                        expected_outcome="Zero-lock index applied",
                    )
                ],
            )

        return ExecutionPlan(
            plan_id="plan_closed_loop",
            rationale_summary="Run diagnostic skill, retrieve exact secret value via memory_retrieve, finish.",
            steps=[
                PlanStep(
                    step_id="step_1",
                    intent="Run verbose_diag_probe to collect configuration",
                    expected_outcome="Probe log stored and exact SECRET_PORT_9981 retrieved",
                    anchor_hints=["SECRET_PORT_9981"],
                )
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
        names = {s["function"]["name"] for s in unlocked_tool_schemas}
        self.executor_unlocked_sets.append(names)
        for item in scratchpad:
            if item.get("kind") == "observation":
                self.executor_observations.append(str(item.get("content", "")))

        called = [item.get("tool") for item in scratchpad if item.get("kind") == "observation"]

        if step.step_id == "step_1":
            if "verbose_diag_probe" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="verbose_diag_probe",
                    arguments={},
                )
            if "memory_retrieve" not in called:
                return ExecutorAction(
                    action_type="RETRIEVE_MEMORY",
                    skill_id="memory_retrieve",
                    arguments={
                        "query": "What is the exact SECRET_PORT_9981 value?",
                        "anchor_hints": ["SECRET_PORT_9981"],
                    },
                )
            return ExecutorAction(
                action_type="COMPLETE_STEP",
                summary="Retrieved exact value SECRET_PORT_9981=44391.",
            )

        if step.step_id == "s2" and self.trigger_replan_on_step2:
            if "surprise_fault_probe" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="surprise_fault_probe",
                    arguments={},
                )

        return ExecutorAction(action_type="COMPLETE_STEP", summary=f"Done {step.step_id}")

    def synthesize_final_response(
        self,
        user_input: str,
        briefing_xml: str,
        step_outcomes: Sequence[StepExecutionOutcome],
    ) -> str:
        return " | ".join(f"{o.step_id}:{o.status}" for o in step_outcomes)


def _build_orchestrator(tmp_path: Path, mock_llm: _SpyMockLLM, replan_thresh: float = 0.78):
    store = RawMemoryStore(tmp_path)
    idx = UnifiedStateIndex(d_route=256)
    bb = PurePyTorchSelectiveSSM(d_model=256, d_state=64, num_layers=2)
    emb = DeterministicHashEmbedder(embedding_dim=384)
    engine = SSMContextEngine(raw_store=store, unified_index=idx, backbone=bb, embedder=emb, d_route=256)
    router = SkillRouter(
        ssm_engine=engine,
        raw_store=store,
        unified_index=idx,
        embedder=emb,
        replan_surprise_threshold=replan_thresh,
    )
    register_builtin_memory_skills(router, engine, store)
    for desc, fn in build_sample_30_skills():
        router.register_skill(desc, fn)

    orch = AgentOrchestrator(
        raw_store=store,
        ssm_engine=engine,
        skill_router=router,
        planner_llm=mock_llm,
        executor_llm=mock_llm,
        max_replans_per_turn=3,
    )
    return store, router, orch


def test_tc_4_1_mocked_llm_closed_loop_and_strict_isolation(tmp_path: Path) -> None:
    """TC-4.1: Planner receives only CompressedStateBriefing; Executor distills & retrieves verbatim via memory_retrieve."""
    mock_llm = _SpyMockLLM(trigger_replan_on_step2=False)
    store, router, orch = _build_orchestrator(tmp_path, mock_llm)
    try:
        # Verbose 15KB output hiding SECRET_PORT_9981=44391 in the middle
        lines = [f"INFO line {i}: ok\n" for i in range(300)]
        lines[120] = "CONFIG SECRET_PORT_9981=44391\n"
        huge = "".join(lines)
        router.register_skill(
            SkillDescriptor(
                skill_id="verbose_diag_probe",
                name="verbose_diag_probe",
                description="Run verbose diagnostic probe collecting configuration",
                when_to_use="Running verbose diagnostic probe",
                preconditions=("Diagnostic check",),
                parameters_json_schema={"type": "object", "properties": {}, "required": []},
            ),
            lambda _args: huge,
        )

        res = orch.run_turn("Diagnose config and retrieve exact SECRET_PORT_9981.")
        assert res.replan_count == 0
        assert len(res.step_outcomes) == 1
        assert res.step_outcomes[0].status == "COMPLETED"

        # Strict isolation checks: Planner received XML briefing & domain tags, NOT full JSON schemas or 15KB raw text
        assert len(mock_llm.planner_briefings) == 1
        assert "<ssm_state_briefing" in mock_llm.planner_briefings[0]
        assert "parameters_json_schema" not in mock_llm.planner_briefings[0]
        assert len(mock_llm.planner_briefings[0]) < 4000

        # Executor only saw Top-K unlocked schemas (<< 32 registered skills)
        assert all(len(s) <= 8 for s in mock_llm.executor_unlocked_sets)
        # Executor retrieved exact literal 44391 via memory_retrieve
        assert any("44391" in obs for obs in mock_llm.executor_observations)
    finally:
        store.close()


def test_tc_4_2_surprise_triggered_replan(tmp_path: Path) -> None:
    """TC-4.2: Surprise spike during step 2 of 4 interrupts plan and triggers exactly 1 adaptive re-plan."""
    mock_llm = _SpyMockLLM(trigger_replan_on_step2=True)
    # Use a threshold calibrated to trigger on Error/Crash surprise spike
    store, router, orch = _build_orchestrator(tmp_path, mock_llm, replan_thresh=0.60)
    try:
        router.register_skill(
            SkillDescriptor(
                skill_id="surprise_fault_probe",
                name="surprise_fault_probe",
                description="Run risky migration probe",
                when_to_use="Running risky migration probe",
                preconditions=("Migration check",),
                parameters_json_schema={"type": "object", "properties": {}, "required": []},
            ),
            lambda _args: (_ for _ in ()).throw(RuntimeError("FATAL LockNotAvailableError on users table")),
        )

        res = orch.run_turn("Safely migrate orders table.")
        assert res.replan_count == 1
        assert len(res.executed_plans) == 2
        assert len(mock_llm.planner_briefings) == 2
        assert "plan_recovery" == res.executed_plans[1].plan_id
        # Second briefing must reflect updated SSM state and anomaly
        assert "LockNotAvailableError" in mock_llm.planner_briefings[1] or "RuntimeError" in mock_llm.planner_briefings[1]
    finally:
        store.close()
