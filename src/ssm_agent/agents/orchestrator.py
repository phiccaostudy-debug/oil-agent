"""AgentOrchestrator strictly implementing ARCHITECTURE.md Section 6.7."""

from __future__ import annotations

from typing import Any

from ssm_agent.core.types import (
    AgentTurnResult,
    CompressedStateBriefing,
    EventType,
    ExecutionPlan,
    PlanStep,
    SSMHiddenState,
    StepExecutionOutcome,
)
from ssm_agent.memory.raw_store import RawMemoryStore
from ssm_agent.routing.skill_router import SkillRouter
from ssm_agent.ssm.context_engine import SSMContextEngine

from .executor import ExecutorAgent
from .planner import PlannerAgent


class AgentOrchestrator:
    """
    Bộ điều phối vòng lặp nhận thức khép kín kết nối User <-> SSM <-> Planner <-> Executor <-> Tools.
    """

    def __init__(
        self,
        raw_store: RawMemoryStore,
        ssm_engine: SSMContextEngine,
        skill_router: SkillRouter,
        planner_llm: Any,
        executor_llm: Any,
        max_replans_per_turn: int = 3,
        max_tool_calls_per_step: int = 6,
        planner_token_budget: int = 800,
    ) -> None:
        self._raw_store = raw_store
        self._ssm_engine = ssm_engine
        self._skill_router = skill_router
        self._planner_llm = planner_llm
        self._executor_llm = executor_llm
        self._max_replans_per_turn = max_replans_per_turn
        self._max_tool_calls_per_step = max_tool_calls_per_step
        self._planner_token_budget = planner_token_budget

        self._planner = PlannerAgent(planner_llm)
        self._executor = ExecutorAgent(
            llm_client=executor_llm,
            ssm_engine=ssm_engine,
            skill_router=skill_router,
            max_tool_calls_per_step=max_tool_calls_per_step,
        )

    def run_turn(self, user_input: str) -> AgentTurnResult:
        user_rec = self._raw_store.append(user_input, EventType.USER_INPUT)
        self._ssm_engine.ingest(user_rec, user_input)

        briefing = self._ssm_engine.build_planner_context(
            active_user_goal=user_input,
            token_budget=self._planner_token_budget,
        )
        current_plan = self.generate_plan(user_input, briefing)
        executed_plans: list[ExecutionPlan] = [current_plan]
        self._ingest_plan_event(current_plan)

        step_outcomes: list[StepExecutionOutcome] = []
        recent_step_handoff: list[str] = []
        replan_count = 0

        while True:
            triggered_replan = False
            for step in current_plan.steps:
                if recent_step_handoff:
                    plan_ctx = (
                        f"{current_plan.rationale_summary}\n"
                        "Recent Completed Steps:\n" + "\n".join(recent_step_handoff[-4:])
                    )
                else:
                    plan_ctx = current_plan.rationale_summary

                outcome = self.execute_step(step, plan_ctx)
                step_outcomes.append(outcome)
                recent_step_handoff.append(
                    f"- {outcome.step_id} [{outcome.status}] tools={list(outcome.invoked_skills)}: "
                    f"{outcome.executor_summary[:220]}"
                )

                ev_type = (
                    EventType.ERROR_EVENT
                    if outcome.status in ("BLOCKED", "NEEDS_REPLAN")
                    else EventType.STEP_THOUGHT
                )
                step_text = f"Step {outcome.step_id} [{outcome.status}]: {outcome.executor_summary}"
                step_rec = self._raw_store.append(step_text, ev_type, step_id=outcome.step_id)
                self._ssm_engine.ingest(step_rec, step_text)

                if (
                    self.should_replan(outcome, self._ssm_engine.get_state())
                    and replan_count < self._max_replans_per_turn
                ):
                    replan_count += 1
                    new_briefing = self._ssm_engine.build_planner_context(
                        active_user_goal=user_input,
                        token_budget=self._planner_token_budget,
                    )
                    current_plan = self.generate_plan(user_input, new_briefing)
                    executed_plans.append(current_plan)
                    self._ingest_plan_event(current_plan)
                    triggered_replan = True
                    break

            if not triggered_replan:
                break

        final_briefing = self._ssm_engine.build_planner_context(
            active_user_goal=user_input,
            token_budget=self._planner_token_budget,
        )
        final_response = self._planner.synthesize_final_response(
            user_input=user_input,
            briefing=final_briefing,
            step_outcomes=step_outcomes,
        )
        fin_rec = self._raw_store.append(final_response, EventType.SYSTEM_NOTE)
        final_state, _, _ = self._ssm_engine.ingest(fin_rec, final_response)

        return AgentTurnResult(
            final_response=final_response,
            executed_plans=tuple(executed_plans),
            step_outcomes=tuple(step_outcomes),
            final_ssm_step=final_state.step,
            replan_count=replan_count,
        )

    def _ingest_plan_event(self, plan: ExecutionPlan) -> None:
        summary = f"Plan {plan.plan_id}: {plan.rationale_summary} ({len(plan.steps)} steps)"
        rec = self._raw_store.append(summary, EventType.PLAN_CREATED)
        self._ssm_engine.ingest(rec, summary)

    def generate_plan(
        self,
        user_goal: str,
        briefing: CompressedStateBriefing,
    ) -> ExecutionPlan:
        domains = self._skill_router.list_capability_domains()
        return self._planner.generate_plan(
            user_goal=user_goal,
            briefing=briefing,
            capability_domains=domains,
        )

    def execute_step(
        self,
        step: PlanStep,
        plan_context_header: str,
    ) -> StepExecutionOutcome:
        return self._executor.execute_step(
            step=step,
            plan_context_header=plan_context_header,
        )

    def should_replan(
        self,
        outcome: StepExecutionOutcome,
        current_state: SSMHiddenState,
    ) -> bool:
        if outcome.status in ("BLOCKED", "NEEDS_REPLAN"):
            return True
        if outcome.max_surprise_observed > self._skill_router._replan_surprise_threshold:
            return True
        return False
