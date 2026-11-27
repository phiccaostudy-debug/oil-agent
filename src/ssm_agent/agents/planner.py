"""PlannerAgent and pluggable LLM clients (OpenAI-compatible + offline ScriptedDemoLLMClient)."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Sequence

from ssm_agent.core.exceptions import LLMProtocolError
from ssm_agent.core.protocols import LLMClient
from ssm_agent.core.types import (
    CompressedStateBriefing,
    ExecutionPlan,
    ExecutorAction,
    PlanStep,
    StepExecutionOutcome,
)

from .prompts import PLANNER_SYSTEM_PROMPT


class PlannerAgent:
    """Wrapper gọi LLM Planner chỉ từ CompressedStateBriefing + capability domain tags."""

    def __init__(self, llm_client: LLMClient, system_prompt: str = PLANNER_SYSTEM_PROMPT) -> None:
        self._llm = llm_client
        self._system_prompt = system_prompt

    def generate_plan(
        self,
        user_goal: str,
        briefing: CompressedStateBriefing,
        capability_domains: Sequence[str],
    ) -> ExecutionPlan:
        return self._llm.generate_plan(
            system_prompt=self._system_prompt,
            user_goal=user_goal,
            briefing_xml=briefing.rendered_xml,
            capability_domains=capability_domains,
        )

    def synthesize_final_response(
        self,
        user_input: str,
        briefing: CompressedStateBriefing,
        step_outcomes: Sequence[StepExecutionOutcome],
    ) -> str:
        return self._llm.synthesize_final_response(
            user_input=user_input,
            briefing_xml=briefing.rendered_xml,
            step_outcomes=step_outcomes,
        )


def _extract_json_object(text: str) -> str:
    """Loại bỏ markdown code fences và trích xuất khối JSON object ngoài cùng."""
    fenced = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text.strip(),
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()
    start = fenced.find("{")
    end = fenced.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return fenced[start : end + 1]
    return fenced


class OpenAICompatibleLLMClient:
    """Live LLM client tương thích OpenAI / 9router / Ollama / vLLM / Gemini OpenAI endpoint."""

    def __init__(
        self,
        model: str,
        api_key: str = "ollama",
        base_url: str | None = None,
        temperature: float = 0.1,
        timeout_sec: float = 45.0,
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_sec, max_retries=2)
        self._model = model
        self._temperature = temperature
        self.base_url: str | None = base_url
        self.active_model: str = model
        self.total_calls: int = 0
        self.usage_metadata: dict[str, int] = {
            "promptTokenCount": 0,
            "candidatesTokenCount": 0,
        }

    def _chat_completion(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = True,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "temperature": self._temperature,
            "messages": messages,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Fallback if upstream router/model rejects response_format={"type": "json_object"}
            if json_mode and "response_format" in str(exc).lower():
                kwargs.pop("response_format", None)
                resp = self._client.chat.completions.create(**kwargs)
            else:
                raise

        self.total_calls += 1
        usage = getattr(resp, "usage", None)
        if usage is not None:
            self.usage_metadata["promptTokenCount"] += int(getattr(usage, "prompt_tokens", 0) or 0)
            self.usage_metadata["candidatesTokenCount"] += int(getattr(usage, "completion_tokens", 0) or 0)

        raw = resp.choices[0].message.content or ("{}" if json_mode else "")
        return _extract_json_object(raw) if json_mode else raw.strip()

    def generate_plan(
        self,
        system_prompt: str,
        user_goal: str,
        briefing_xml: str,
        capability_domains: Sequence[str],
    ) -> ExecutionPlan:
        prompt = (
            f"User Goal: {user_goal}\n\n"
            f"Capability Domains: {', '.join(capability_domains)}\n\n"
            f"{briefing_xml}\n\n"
            "Instructions:\n"
            "- Produce 2 to 5 concise PlanSteps.\n"
            "- Return ONLY valid JSON matching schema:\n"
            '{"plan_id": "plan_1", "rationale_summary": "...", "steps": '
            '[{"step_id": "step_1", "intent": "...", "expected_outcome": "...", "anchor_hints": ["..."]}]}'
        )
        raw = self._chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            json_mode=True,
        )
        try:
            data = json.loads(raw)
            return ExecutionPlan.model_validate(_normalize_plan_dict(data))
        except Exception as exc:
            raise LLMProtocolError(f"Invalid ExecutionPlan JSON from LLM: {exc}\nRaw: {raw}") from exc

    def decide_executor_action(
        self,
        system_prompt: str,
        step: PlanStep,
        plan_header: str,
        unlocked_tool_schemas: Sequence[dict[str, Any]],
        scratchpad: Sequence[dict[str, Any]],
    ) -> ExecutorAction:
        valid_ids = [s["function"]["name"] for s in unlocked_tool_schemas]
        prompt = (
            f"Plan Context: {plan_header}\n"
            f"Current Step ({step.step_id}): {step.intent}\n"
            f"Expected Outcome: {step.expected_outcome}\n"
            f"Anchor Hints: {step.anchor_hints}\n\n"
            f"Valid Unlocked Skill IDs: {valid_ids}\n"
            f"Unlocked Tool Schemas:\n{json.dumps(list(unlocked_tool_schemas), ensure_ascii=False)}\n\n"
            f"Step Scratchpad:\n{json.dumps(list(scratchpad), ensure_ascii=False)}\n\n"
            "Rules:\n"
            "- ONLY call a skill_id from Valid Unlocked Skill IDs.\n"
            "- Do NOT repeat identical (skill_id, arguments) already recorded in Step Scratchpad.\n"
            "- Use RETRIEVE_MEMORY (or memory_retrieve) when exact literals, file lines, or truncated output details are needed.\n"
            "- Emit COMPLETE_STEP with a factual `summary` as soon as the step's expected_outcome is satisfied.\n"
            "- In `COMPLETE_STEP.summary`, copy ALL exact numbers, file paths, variable names, and identifiers observed in Step Scratchpad verbatim.\n"
            "Return ONLY valid JSON matching:\n"
            '{"action_type": "CALL_TOOL|RETRIEVE_MEMORY|COMPLETE_STEP|BLOCKED|NEEDS_REPLAN", '
            '"thought": "...", "skill_id": "string or null", "arguments": {}, "summary": "..."}'
        )
        raw = self._chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            json_mode=True,
        )
        try:
            data = json.loads(raw)
            return ExecutorAction.model_validate(_normalize_action_dict(data))
        except Exception as exc:
            raise LLMProtocolError(f"Invalid ExecutorAction JSON from LLM: {exc}\nRaw: {raw}") from exc

    def synthesize_final_response(
        self,
        user_input: str,
        briefing_xml: str,
        step_outcomes: Sequence[StepExecutionOutcome],
    ) -> str:
        outcomes_txt = "\n".join(
            f"- {o.step_id} [{o.status}]: {o.executor_summary}"
            for o in step_outcomes
        )
        content = self._chat_completion(
            messages=[
                {"role": "system", "content": "Summarize the completed agent work concisely and accurately."},
                {"role": "user", "content": f"Goal: {user_input}\n\n{briefing_xml}\n\nOutcomes:\n{outcomes_txt}"},
            ],
            json_mode=False,
        )
        return content or outcomes_txt


def extract_gemini_text(resp_dict: dict[str, Any], json_mode: bool = False) -> str:
    """Trích xuất text từ response của Gemini API, bỏ qua các thinking parts (thought=True)."""
    candidates = resp_dict.get("candidates") or []
    if not candidates:
        raise LLMProtocolError(f"Gemini returned no candidates: {resp_dict}")

    parts = candidates[0].get("content", {}).get("parts", [])
    non_thought = [
        str(p["text"])
        for p in parts
        if isinstance(p, dict) and "text" in p and not p.get("thought", False)
    ]
    if not non_thought:
        non_thought = [
            str(p["text"])
            for p in parts
            if isinstance(p, dict) and "text" in p
        ]
    text = "\n".join(non_thought).strip()

    if json_mode:
        # Strip optional markdown code fences
        fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        start = fenced.find("{")
        end = fenced.rfind("}")
        if start != -1 and end != -1 and end >= start:
            return fenced[start : end + 1]
        return fenced
    return text


def _normalize_plan_dict(data: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(data)
    if not normalized.get("plan_id"):
        normalized["plan_id"] = f"plan_{uuid.uuid4().hex[:6]}"
    if not normalized.get("rationale_summary"):
        normalized["rationale_summary"] = "Generated plan"
    steps = normalized.get("steps")
    if isinstance(steps, list):
        clean_steps = []
        for idx, s in enumerate(steps):
            if not isinstance(s, dict):
                continue
            sd = dict(s)
            if not sd.get("step_id"):
                sd["step_id"] = f"step_{idx + 1}"
            if sd.get("anchor_hints") is None:
                sd["anchor_hints"] = []
            clean_steps.append(sd)
        normalized["steps"] = clean_steps
    return normalized


def _normalize_action_dict(data: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(data)
    if normalized.get("arguments") is None:
        normalized["arguments"] = {}
    if normalized.get("thought") is None:
        normalized["thought"] = ""
    if normalized.get("summary") is None:
        normalized["summary"] = ""
    skill_id = normalized.get("skill_id")
    if isinstance(skill_id, str) and skill_id.startswith("functions."):
        normalized["skill_id"] = skill_id[len("functions.") :]
    return normalized


class GeminiLLMClient:
    """
    Zero-dependency native Gemini client hỗ trợ cả Vertex AI Express Mode (`AQ.*`)
    và Google AI Studio (`AIza*`) qua urllib.request, tự động fallback endpoint & model.
    """

    _VERTEX_ENDPOINT = "https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent"
    _AISTUDIO_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    _FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-flash-lite-latest", "gemini-flash-latest")

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.1,
        timeout_sec: float = 25.0,
    ) -> None:
        self._api_key = api_key.strip()
        self._model = model
        self._temperature = temperature
        self._timeout_sec = timeout_sec

        self.total_calls: int = 0
        self.active_model: str | None = None
        self.active_endpoint: str | None = None
        self.usage_metadata: dict[str, int] = {
            "promptTokenCount": 0,
            "candidatesTokenCount": 0,
        }

    def _endpoint_candidates(self) -> list[str]:
        if self.active_endpoint is not None:
            others = [e for e in (self._AISTUDIO_ENDPOINT, self._VERTEX_ENDPOINT) if e != self.active_endpoint]
            return [self.active_endpoint, *others]
        return [self._AISTUDIO_ENDPOINT, self._VERTEX_ENDPOINT]

    def _model_candidates(self) -> list[str]:
        base = [self._model, *self._FALLBACK_MODELS]
        if self.active_model is not None:
            base = [self.active_model, *base]
        return list(dict.fromkeys(base))

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = True,
    ) -> str:
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self._temperature,
                **({"responseMimeType": "application/json"} if json_mode else {}),
            },
        }
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        errors: list[str] = []

        for attempt in range(2):
            saw_rate_limit = False
            for ep_template in self._endpoint_candidates():
                for model_name in self._model_candidates():
                    url = ep_template.format(model=model_name)
                    req = urllib.request.Request(
                        url,
                        data=body_bytes,
                        method="POST",
                        headers={
                            "Content-Type": "application/json",
                            "x-goog-api-key": self._api_key,
                        },
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
                            resp_dict = json.loads(resp.read().decode("utf-8"))
                        self.active_endpoint = ep_template
                        self.active_model = model_name
                        self.total_calls += 1
                        usage = resp_dict.get("usageMetadata") or {}
                        self.usage_metadata["promptTokenCount"] += int(usage.get("promptTokenCount", 0))
                        self.usage_metadata["candidatesTokenCount"] += int(usage.get("candidatesTokenCount", 0))
                        return extract_gemini_text(resp_dict, json_mode=json_mode)
                    except urllib.error.HTTPError as exc:
                        err_body = exc.read().decode("utf-8", errors="replace")[:300]
                        errors.append(f"{model_name}@{ep_template.split('/')[2]} HTTP {exc.code}: {err_body}")
                        if exc.code == 429:
                            saw_rate_limit = True
                        continue
                    except (urllib.error.URLError, TimeoutError, OSError) as exc:
                        errors.append(f"{model_name}@{ep_template.split('/')[2]} Network/Timeout: {exc}")
                        continue
            if saw_rate_limit and attempt == 0:
                time.sleep(15.0)
                continue
            break

        raise LLMProtocolError("All Gemini endpoint/model attempts failed:\n" + "\n".join(errors))

    def generate_plan(
        self,
        system_prompt: str,
        user_goal: str,
        briefing_xml: str,
        capability_domains: Sequence[str],
    ) -> ExecutionPlan:
        prompt = (
            f"User Goal: {user_goal}\n\n"
            f"Capability Domains: {', '.join(capability_domains)}\n\n"
            f"{briefing_xml}\n\n"
            "Instructions:\n"
            "- Produce 2 to 4 concise PlanSteps.\n"
            "- If <salient_anomalies> shows errors or lock contention (e.g. LockNotAvailableError), "
            "formulate a non-blocking recovery plan (inspect constraints / retrieve exact memory / use concurrent index).\n"
            "- Return ONLY valid JSON matching:\n"
            '{"plan_id": "plan_1", "rationale_summary": "...", "steps": '
            '[{"step_id": "step_1", "intent": "...", "expected_outcome": "...", "anchor_hints": ["..."]}]}'
        )
        raw = self._call_gemini(system_prompt=system_prompt, user_prompt=prompt, json_mode=True)
        try:
            data = json.loads(raw)
            return ExecutionPlan.model_validate(_normalize_plan_dict(data))
        except Exception as exc:
            raise LLMProtocolError(f"Invalid ExecutionPlan JSON from Gemini: {exc}\nRaw: {raw}") from exc

    def decide_executor_action(
        self,
        system_prompt: str,
        step: PlanStep,
        plan_header: str,
        unlocked_tool_schemas: Sequence[dict[str, Any]],
        scratchpad: Sequence[dict[str, Any]],
    ) -> ExecutorAction:
        valid_ids = [s["function"]["name"] for s in unlocked_tool_schemas]
        prompt = (
            f"Plan Context: {plan_header}\n"
            f"Current Step ({step.step_id}): {step.intent}\n"
            f"Expected Outcome: {step.expected_outcome}\n"
            f"Anchor Hints: {step.anchor_hints}\n\n"
            f"Valid Unlocked Skill IDs: {valid_ids}\n"
            f"Unlocked Tool Schemas:\n{json.dumps(list(unlocked_tool_schemas), ensure_ascii=False)}\n\n"
            f"Step Scratchpad:\n{json.dumps(list(scratchpad), ensure_ascii=False)}\n\n"
            "Rules:\n"
            "- ONLY call a skill_id from Valid Unlocked Skill IDs.\n"
            "- Do NOT repeat identical (skill_id, arguments) already recorded in Step Scratchpad.\n"
            "- Use RETRIEVE_MEMORY (or memory_retrieve) when exact literals, file lines, or truncated output details are needed.\n"
            "- Emit COMPLETE_STEP with a factual `summary` as soon as the step's expected_outcome is satisfied.\n"
            "- In `COMPLETE_STEP.summary`, copy ALL exact numbers, file paths, variable names, and identifiers observed in Step Scratchpad verbatim.\n"
            "Return ONLY valid JSON matching:\n"
            '{"action_type": "CALL_TOOL|RETRIEVE_MEMORY|COMPLETE_STEP|BLOCKED|NEEDS_REPLAN", '
            '"thought": "...", "skill_id": "string or null", "arguments": {}, "summary": "..."}'
        )
        raw = self._call_gemini(system_prompt=system_prompt, user_prompt=prompt, json_mode=True)
        try:
            data = json.loads(raw)
            return ExecutorAction.model_validate(_normalize_action_dict(data))
        except Exception as exc:
            raise LLMProtocolError(f"Invalid ExecutorAction JSON from Gemini: {exc}\nRaw: {raw}") from exc

    def synthesize_final_response(
        self,
        user_input: str,
        briefing_xml: str,
        step_outcomes: Sequence[StepExecutionOutcome],
    ) -> str:
        outcomes_txt = "\n".join(
            f"- {o.step_id} [{o.status}]: {o.executor_summary}"
            for o in step_outcomes
        )
        prompt = (
            f"User Goal: {user_input}\n\n"
            f"{briefing_xml}\n\n"
            f"Executed Step Outcomes:\n{outcomes_txt}\n\n"
            "Provide a clear, factual final response preserving any exact numbers, file paths, and identifiers observed."
        )
        return self._call_gemini(
            system_prompt="Summarize the completed agent work concisely and accurately without inventing values.",
            user_prompt=prompt,
            json_mode=False,
        )


class ScriptedDemoLLMClient:
    """Offline deterministic client used for demo_closed_loop.py without needing external API keys."""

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
                plan_id=f"plan_{uuid.uuid4().hex[:6]}",
                rationale_summary="Run SQL migration dry-run first, then apply safe migration.",
                steps=[
                    PlanStep(
                        step_id="step_1",
                        intent="Run SQL migration dry-run check for orders table",
                        expected_outcome="Verify migration lock safety",
                        anchor_hints=["orders", "rev_042"],
                    ),
                    PlanStep(
                        step_id="step_2",
                        intent="Apply SQL index migration on orders",
                        expected_outcome="Migration completes cleanly",
                        anchor_hints=["orders"],
                    ),
                ],
            )

        return ExecutionPlan(
            plan_id=f"plan_{uuid.uuid4().hex[:6]}",
            rationale_summary="Dry-run hit LockNotAvailableError; retrieve exact schema.sql FK details then apply CONCURRENTLY.",
            steps=[
                PlanStep(
                    step_id="step_replan_1",
                    intent="Inspect SQL table schema and retrieve exact foreign key constraints from memory",
                    expected_outcome="Confirm exact column and index names (legacy_uid, idx_orders_uid, schema.sql:142)",
                    anchor_hints=["schema.sql:142", "legacy_uid", "idx_orders_uid"],
                ),
                PlanStep(
                    step_id="step_replan_2",
                    intent="Apply non-blocking SQL CONCURRENTLY index on orders table",
                    expected_outcome="Zero-downtime index creation completed",
                    anchor_hints=["idx_orders_uid", "orders"],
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
        unlocked_names = {s["function"]["name"] for s in unlocked_tool_schemas}
        called = [item.get("tool") for item in scratchpad if item.get("kind") == "observation"]

        if step.step_id == "step_1":
            if "sql_dry_run_migration" not in called and "sql_dry_run_migration" in unlocked_names:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    thought="Run dry-run migration on rev_042.",
                    skill_id="sql_dry_run_migration",
                    arguments={"migration_id": "rev_042"},
                )
            return ExecutorAction(
                action_type="COMPLETE_STEP",
                summary="Dry-run executed.",
            )

        if step.step_id == "step_replan_1":
            if "sql_inspect_schema" not in called and "sql_inspect_schema" in unlocked_names:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    thought="Inspect orders schema to capture exact DDL.",
                    skill_id="sql_inspect_schema",
                    arguments={"table_name": "orders"},
                )
            if "memory_retrieve" not in called:
                return ExecutorAction(
                    action_type="RETRIEVE_MEMORY",
                    thought="Retrieve exact verbatim details from RawMemoryStore for LockNotAvailableError and schema.sql:142.",
                    skill_id="memory_retrieve",
                    arguments={
                        "query": "LockNotAvailableError idx_orders_uid schema.sql:142",
                        "anchor_hints": ["LockNotAvailableError", "idx_orders_uid", "schema.sql:142"],
                        "top_k": 2,
                    },
                )
            return ExecutorAction(
                action_type="COMPLETE_STEP",
                summary="Verified exact constraint legacy_uid / idx_orders_uid at schema.sql:142 via memory_retrieve.",
            )

        if step.step_id == "step_replan_2":
            if "sql_apply_concurrent_index" not in called and "sql_apply_concurrent_index" in unlocked_names:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    thought="Create index concurrently to avoid blocking users table.",
                    skill_id="sql_apply_concurrent_index",
                    arguments={"index_name": "idx_orders_uid", "table_name": "orders"},
                )
            return ExecutorAction(
                action_type="COMPLETE_STEP",
                summary="Created idx_orders_uid CONCURRENTLY on orders without blocking writes.",
            )

        return ExecutorAction(action_type="COMPLETE_STEP", summary=f"Completed {step.step_id}.")

    def synthesize_final_response(
        self,
        user_input: str,
        briefing_xml: str,
        step_outcomes: Sequence[StepExecutionOutcome],
    ) -> str:
        lines = [f"Completed goal: {user_input}"]
        for o in step_outcomes:
            lines.append(f"- {o.step_id} [{o.status}]: {o.executor_summary}")
        return "\n".join(lines)
