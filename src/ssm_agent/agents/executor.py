"""ExecutorAgent running scoped ReAct loops per PlanStep with Top-K unlocked tools."""

from __future__ import annotations

from typing import Any

from ssm_agent.core.exceptions import SkillNotUnlockedError, SkillRegistrationError
from ssm_agent.core.protocols import LLMClient
from ssm_agent.core.types import (
    ByteSpanPointer,
    PlanStep,
    StepExecutionOutcome,
)
from ssm_agent.routing.skill_router import SkillRouter
from ssm_agent.ssm.context_engine import SSMContextEngine

from .prompts import EXECUTOR_SYSTEM_PROMPT


class ExecutorAgent:
    """Thực thi từng PlanStep với ngữ cảnh cô lập: chỉ Top-K skills mở khóa + memory_retrieve."""

    def __init__(
        self,
        llm_client: LLMClient,
        ssm_engine: SSMContextEngine,
        skill_router: SkillRouter,
        system_prompt: str = EXECUTOR_SYSTEM_PROMPT,
        max_tool_calls_per_step: int = 6,
        distill_token_budget: int = 350,
        retrieval_max_tokens: int = 1200,
    ) -> None:
        self._llm = llm_client
        self._ssm_engine = ssm_engine
        self._skill_router = skill_router
        self._system_prompt = system_prompt
        self._max_tool_calls_per_step = max_tool_calls_per_step
        self._distill_token_budget = distill_token_budget
        self._retrieval_max_tokens = retrieval_max_tokens

    def execute_step(
        self,
        step: PlanStep,
        plan_context_header: str,
        top_k_skills: int = 5,
    ) -> StepExecutionOutcome:
        routed = self._skill_router.select_top_k_skills(
            step_intent=step.intent,
            top_k=top_k_skills,
        )
        unlocked_ids = {r.descriptor.skill_id for r in routed}
        unlocked_schemas = self._skill_router.format_tool_schemas_for_executor(routed)

        scratchpad: list[dict[str, Any]] = []
        invoked_skills: list[str] = []
        produced_pointers: list[ByteSpanPointer] = []
        seen_retrievals: set[tuple[str, tuple[str, ...]]] = set()
        seen_retrieved_chunks: set[str] = set()
        retrieval_calls_in_step = 0
        max_surprise = 0.0

        for _ in range(self._max_tool_calls_per_step):
            action = self._llm.decide_executor_action(
                system_prompt=self._system_prompt,
                step=step,
                plan_header=plan_context_header,
                unlocked_tool_schemas=unlocked_schemas,
                scratchpad=scratchpad,
            )

            if action.action_type == "COMPLETE_STEP":
                return StepExecutionOutcome(
                    step_id=step.step_id,
                    status="COMPLETED",
                    executor_summary=action.summary or f"Completed {step.step_id}",
                    invoked_skills=tuple(invoked_skills),
                    produced_pointers=tuple(produced_pointers),
                    max_surprise_observed=max_surprise,
                )

            if action.action_type == "BLOCKED":
                return StepExecutionOutcome(
                    step_id=step.step_id,
                    status="BLOCKED",
                    executor_summary=action.summary or action.thought or f"Blocked at {step.step_id}",
                    invoked_skills=tuple(invoked_skills),
                    produced_pointers=tuple(produced_pointers),
                    max_surprise_observed=max_surprise,
                )

            if action.action_type == "NEEDS_REPLAN":
                return StepExecutionOutcome(
                    step_id=step.step_id,
                    status="NEEDS_REPLAN",
                    executor_summary=action.summary or action.thought or f"Replan requested at {step.step_id}",
                    invoked_skills=tuple(invoked_skills),
                    produced_pointers=tuple(produced_pointers),
                    max_surprise_observed=max_surprise,
                )

            # Handle direct lossless memory retrieval (no raw-echo loop back into RawMemoryStore)
            if action.action_type == "RETRIEVE_MEMORY" or action.skill_id == "memory_retrieve":
                args = action.arguments or {}
                query = str(args.get("query") or step.intent)
                raw_hints = args.get("anchor_hints") or step.anchor_hints
                hints = [str(h) for h in raw_hints] if isinstance(raw_hints, list) else [str(raw_hints)]
                top_m = int(args.get("top_k", 4))
                ret_key = (query.strip().lower(), tuple(sorted(h.strip().lower() for h in hints)))
                if ret_key in seen_retrievals or retrieval_calls_in_step >= 2:
                    scratchpad.append(
                        {
                            "kind": "note",
                            "tool": "memory_retrieve",
                            "content": (
                                "Additional memory_retrieve skipped (results already in scratchpad above "
                                "or step retrieval cap reached). Proceed directly with fs_read_file / "
                                "fs_write_patch / run_pytest_target or COMPLETE_STEP."
                            ),
                        }
                    )
                    continue
                seen_retrievals.add(ret_key)

                chunks = self._ssm_engine.retrieve_on_demand(
                    query=query,
                    anchor_hints=hints,
                    top_k=top_m,
                    max_total_tokens=self._retrieval_max_tokens,
                )
                novel_chunks = [c for c in chunks if c.record.chunk_id not in seen_retrieved_chunks]
                for c in novel_chunks:
                    seen_retrieved_chunks.add(c.record.chunk_id)

                invoked_skills.append("memory_retrieve")
                retrieval_calls_in_step += 1
                if novel_chunks:
                    retrieved_text = "\n---\n".join(
                        f"[ptr:{c.record.chunk_id}@{c.record.pointer.byte_offset}..{c.record.pointer.byte_offset + c.record.pointer.byte_length}]\n{c.exact_content}"
                        for c in novel_chunks
                    )
                elif chunks:
                    retrieved_text = (
                        "All matching chunks were already retrieved earlier in this step (see scratchpad above). "
                        "Proceed with CALL_TOOL or COMPLETE_STEP."
                    )
                else:
                    retrieved_text = "No matching records found in RawMemoryStore."
                scratchpad.append(
                    {
                        "kind": "observation",
                        "tool": "memory_retrieve",
                        "content": retrieved_text,
                    }
                )
                continue

            if action.action_type == "CALL_TOOL":
                if not action.skill_id:
                    scratchpad.append(
                        {"kind": "error", "content": "CALL_TOOL action missing skill_id."}
                    )
                    continue

                try:
                    distilled = self._skill_router.execute_and_distill(
                        skill_id=action.skill_id,
                        arguments=action.arguments,
                        step_id=step.step_id,
                        step_goal=step.intent,
                        unlocked_skill_ids=unlocked_ids,
                        distill_token_budget=self._distill_token_budget,
                    )
                except (SkillNotUnlockedError, SkillRegistrationError) as exc:
                    scratchpad.append(
                        {
                            "kind": "error",
                            "content": (
                                f"{exc}. Valid unlocked skills for this step are: "
                                f"{sorted(unlocked_ids)}. Use one of them, or COMPLETE_STEP / NEEDS_REPLAN."
                            ),
                        }
                    )
                    continue
                invoked_skills.append(action.skill_id)
                produced_pointers.append(distilled.root_pointer)
                max_surprise = max(max_surprise, distilled.peak_surprise)
                scratchpad.append(
                    {
                        "kind": "observation",
                        "tool": action.skill_id,
                        "content": distilled.distilled_text,
                        "peak_surprise": distilled.peak_surprise,
                    }
                )
                if distilled.triggered_replan_flag:
                    return StepExecutionOutcome(
                        step_id=step.step_id,
                        status="NEEDS_REPLAN",
                        executor_summary=(
                            f"Surprise spike ({distilled.peak_surprise:.2f}) during {action.skill_id}: "
                            f"{distilled.distilled_text[:200]}"
                        ),
                        invoked_skills=tuple(invoked_skills),
                        produced_pointers=tuple(produced_pointers),
                        max_surprise_observed=max_surprise,
                    )

        return StepExecutionOutcome(
            step_id=step.step_id,
            status="COMPLETED",
            executor_summary=f"Finished tool budget for {step.step_id}.",
            invoked_skills=tuple(invoked_skills),
            produced_pointers=tuple(produced_pointers),
            max_surprise_observed=max_surprise,
        )
