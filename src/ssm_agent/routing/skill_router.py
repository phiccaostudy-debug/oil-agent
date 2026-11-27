"""SkillRouter: SSM-mediated Top-K MMR skill triggering & tool output distillation."""

from __future__ import annotations

import json
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from ssm_agent.core.exceptions import SkillNotUnlockedError, SkillRegistrationError
from ssm_agent.core.protocols import TextEmbedder, ToolCallable
from ssm_agent.core.types import (
    DistilledToolOutput,
    EventType,
    NodeKind,
    RoutedSkill,
    SkillDescriptor,
    UnifiedIndexNode,
)
from ssm_agent.memory.raw_store import RawMemoryStore, estimate_token_count
from ssm_agent.ssm.context_engine import SSMContextEngine
from ssm_agent.ssm.unified_index import UnifiedStateIndex

from .distiller import distill_tool_output


class SkillRouter:
    """
    Điều phối Công cụ & Kỹ năng qua trung gian SSM:
    1. Latent Skill Triggering: Chỉ mở khóa Top-K công cụ phù hợp nhất với trạng thái h_t + intent.
    2. Tool Output Distillation: Ghi output thô vào RawMemoryStore, cập nhật h_t, trả về bản tinh gọn.
    """

    def __init__(
        self,
        ssm_engine: SSMContextEngine,
        raw_store: RawMemoryStore,
        unified_index: UnifiedStateIndex,
        embedder: TextEmbedder,
        replan_surprise_threshold: float = 0.78,
    ) -> None:
        self._ssm_engine = ssm_engine
        self._raw_store = raw_store
        self._unified_index = unified_index
        self._embedder = embedder
        self._replan_surprise_threshold = replan_surprise_threshold

        self._descriptors: dict[str, SkillDescriptor] = {}
        self._handlers: dict[str, ToolCallable] = {}

    def register_skill(
        self,
        descriptor: SkillDescriptor,
        handler: ToolCallable,
    ) -> None:
        if not descriptor.skill_id or not descriptor.name:
            raise SkillRegistrationError("skill_id and name must be non-empty.")

        schema_cost = descriptor.schema_token_cost
        if schema_cost <= 0:
            schema_json = json.dumps(
                {
                    "name": descriptor.name,
                    "description": descriptor.description,
                    "parameters": descriptor.parameters_json_schema,
                },
                ensure_ascii=False,
            )
            schema_cost = estimate_token_count(schema_json)
            descriptor = SkillDescriptor(
                skill_id=descriptor.skill_id,
                name=descriptor.name,
                description=descriptor.description,
                when_to_use=descriptor.when_to_use,
                preconditions=descriptor.preconditions,
                parameters_json_schema=descriptor.parameters_json_schema,
                safety_tier=descriptor.safety_tier,
                is_pinned=descriptor.is_pinned,
                schema_token_cost=schema_cost,
            )

        param_props = list(descriptor.parameters_json_schema.get("properties", {}).keys())
        card_text = (
            f"{descriptor.name} ({descriptor.skill_id}): {descriptor.description} "
            f"Parameters: {', '.join(param_props)}."
        )
        precond_text = (
            f"{descriptor.when_to_use} Preconditions: {'; '.join(descriptor.preconditions)}"
        )

        k_sem, k_ctx = self._ssm_engine.encode_skill_keys(card_text, precond_text)
        node = UnifiedIndexNode(
            node_id=f"skill:{descriptor.skill_id}",
            node_kind=NodeKind.TOOL_SKILL,
            semantic_key=k_sem,
            state_affinity_key=k_ctx,
            salience=1.0,
            created_step=self._ssm_engine.get_state().step,
            target_id=descriptor.skill_id,
        )
        self._unified_index.upsert_node(node)
        self._descriptors[descriptor.skill_id] = descriptor
        self._handlers[descriptor.skill_id] = handler

    def list_capability_domains(self) -> list[str]:
        """Trả về danh sách nhãn năng lực mức cao cực gọn (~50 tokens tổng, không kèm JSON schema)."""
        domains: dict[str, int] = {}
        for sid, desc in self._descriptors.items():
            prefix = sid.split("_", 1)[0] if "_" in sid else sid
            domains[prefix] = domains.get(prefix, 0) + 1
        return [f"{dom} ({cnt} skills)" for dom, cnt in sorted(domains.items())]

    def get_total_registered_schema_tokens(self) -> int:
        return sum(d.schema_token_cost for d in self._descriptors.values())

    def select_top_k_skills(
        self,
        step_intent: str,
        top_k: int = 5,
        mmr_lambda: float = 0.70,
    ) -> list[RoutedSkill]:
        q_sem, _, q_ctx_skill = self._ssm_engine.project_routing_queries(step_intent)

        raw_hits = self._unified_index.query(
            q_sem=q_sem,
            q_ctx=q_ctx_skill,
            node_kind=NodeKind.TOOL_SKILL,
            top_k=max(len(self._descriptors), 1),
            alpha_sem=0.68,
            beta_ctx=0.32,
        )

        candidates: list[RoutedSkill] = []
        pinned: list[RoutedSkill] = []
        for node, sem_s, ctx_s in raw_hits:
            desc = self._descriptors.get(node.target_id)
            if desc is None:
                continue
            total_s = 0.68 * sem_s + 0.32 * ctx_s
            routed = RoutedSkill(
                descriptor=desc,
                total_routing_score=total_s,
                state_affinity_score=ctx_s,
                intent_similarity_score=sem_s,
            )
            if desc.is_pinned:
                pinned.append(routed)
            else:
                candidates.append(routed)

        # Apply Maximal Marginal Relevance (MMR) among non-pinned candidates
        selected: list[RoutedSkill] = []
        if candidates and top_k > 0:
            cand_ids = [c.descriptor.skill_id for c in candidates]
            sem_mat = self._unified_index.get_skill_semantic_matrix(cand_ids)
            sem_mat = F.normalize(sem_mat, dim=-1)
            sim_matrix = sem_mat @ sem_mat.T

            remaining = list(range(len(candidates)))
            chosen_indices: list[int] = []

            while remaining and len(chosen_indices) < top_k:
                best_idx = remaining[0]
                best_mmr = float("-inf")
                for idx in remaining:
                    rel = candidates[idx].total_routing_score
                    if not chosen_indices:
                        div_pen = 0.0
                    else:
                        div_pen = max(float(sim_matrix[idx, c_i].item()) for c_i in chosen_indices)
                    mmr_score = mmr_lambda * rel - (1.0 - mmr_lambda) * div_pen
                    if mmr_score > best_mmr:
                        best_mmr = mmr_score
                        best_idx = idx
                chosen_indices.append(best_idx)
                remaining.remove(best_idx)
                selected.append(candidates[best_idx])

        # Always keep pinned skills (Invariant #5: memory_retrieve is always unlocked)
        selected_ids = {s.descriptor.skill_id for s in selected}
        for p in pinned:
            if p.descriptor.skill_id not in selected_ids:
                selected.append(p)
        return selected

    def format_tool_schemas_for_executor(
        self,
        routed_skills: Sequence[RoutedSkill],
    ) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        for rs in routed_skills:
            d = rs.descriptor
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": d.skill_id,
                        "description": d.description,
                        "parameters": d.parameters_json_schema,
                    },
                }
            )
        return schemas

    def execute_and_distill(
        self,
        skill_id: str,
        arguments: dict[str, Any],
        step_id: str,
        step_goal: str,
        unlocked_skill_ids: set[str],
        distill_token_budget: int = 350,
    ) -> DistilledToolOutput:
        desc = self._descriptors.get(skill_id)
        if skill_id not in unlocked_skill_ids and not (desc is not None and desc.is_pinned):
            raise SkillNotUnlockedError(
                f"Skill '{skill_id}' is not unlocked for step '{step_id}'. "
                f"Unlocked: {sorted(unlocked_skill_ids)}"
            )

        handler = self._handlers.get(skill_id)
        if handler is None:
            raise SkillRegistrationError(f"No handler registered for skill '{skill_id}'.")

        call_rec = self._raw_store.append(
            content=f"TOOL_CALL {skill_id} args={json.dumps(arguments, ensure_ascii=False)}",
            event_type=EventType.TOOL_CALL,
            step_id=step_id,
        )
        self._ssm_engine.ingest(
            call_rec,
            f"TOOL_CALL {skill_id} args={json.dumps(arguments, ensure_ascii=False)}",
        )

        is_error = False
        try:
            raw_res = handler(arguments)
            if isinstance(raw_res, dict):
                raw_text = json.dumps(raw_res, ensure_ascii=False, indent=2)
            else:
                raw_text = str(raw_res)
            if (
                raw_text.startswith("EXIT_CODE=")
                and not raw_text.startswith("EXIT_CODE=0")
                and skill_id != "memory_inspect_window"
            ):
                is_error = True
        except Exception as exc:
            is_error = True
            raw_text = f"ToolExecutionError in {skill_id}: {type(exc).__name__}: {exc}"

        event_type = EventType.ERROR_EVENT if is_error else EventType.TOOL_OUTPUT
        root_rec, sub_recs = self._raw_store.append_segmented(
            content=raw_text,
            event_type=event_type,
            step_id=step_id,
        )

        sub_texts = [self._raw_store.dereference(sr.pointer, verify_checksum=True) for sr in sub_recs]
        _, saliences, peak_surprise = self._ssm_engine.ingest_batch(
            list(zip(sub_recs, sub_texts))
        )

        if not is_error:
            cur_state_key = self._ssm_engine.project_current_state_key()
            self._unified_index.update_skill_affinity_ema(
                skill_id=skill_id,
                projected_state_vec=cur_state_key,
                ema_rate=0.05,
            )

        distilled_text = distill_tool_output(
            raw_text=raw_text,
            root_record=root_rec,
            sub_records=sub_recs,
            sub_texts=sub_texts,
            saliences=saliences,
            step_goal=step_goal,
            embedder=self._embedder,
            distill_token_budget=distill_token_budget,
        )

        return DistilledToolOutput(
            skill_id=skill_id,
            root_pointer=root_rec.pointer,
            sub_pointers=tuple(sr.pointer for sr in sub_recs),
            distilled_text=distilled_text,
            raw_byte_length=root_rec.pointer.byte_length,
            distilled_token_count=estimate_token_count(distilled_text),
            peak_salience=max(saliences) if saliences else 0.0,
            peak_surprise=peak_surprise,
            triggered_replan_flag=peak_surprise > self._replan_surprise_threshold,
        )
