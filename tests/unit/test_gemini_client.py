"""Unit tests for GeminiLLMClient response parsing and normalization (offline)."""

from __future__ import annotations

import json

from ssm_agent.agents.planner import (
    OpenAICompatibleLLMClient,
    _normalize_action_dict,
    _normalize_plan_dict,
    extract_gemini_text,
)
from ssm_agent.core.types import ExecutionPlan, ExecutorAction, PlanStep


def test_extract_gemini_text_skips_thinking_parts_and_strips_fences() -> None:
    resp = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"thought": True, "text": "Internal chain of thought..."},
                        {
                            "text": '```json\n{"action_type": "CALL_TOOL", "skill_id": "sql_inspect_schema", "arguments": {"table_name": "orders"}}\n```'
                        },
                    ]
                }
            }
        ]
    }
    extracted = extract_gemini_text(resp, json_mode=True)
    data = json.loads(extracted)
    action = ExecutorAction.model_validate(_normalize_action_dict(data))
    assert action.action_type == "CALL_TOOL"
    assert action.skill_id == "sql_inspect_schema"
    assert action.arguments == {"table_name": "orders"}
    assert action.thought == ""
    assert action.summary == ""


def test_normalize_plan_and_action_handles_null_fields_and_prefix() -> None:
    raw_plan = {
        "plan_id": None,
        "rationale_summary": None,
        "steps": [
            {
                "step_id": None,
                "intent": "Check SQL locks",
                "expected_outcome": "Locks listed",
                "anchor_hints": None,
            }
        ],
    }
    plan = ExecutionPlan.model_validate(_normalize_plan_dict(raw_plan))
    assert plan.plan_id.startswith("plan_")
    assert plan.rationale_summary == "Generated plan"
    assert plan.steps[0].step_id == "step_1"
    assert plan.steps[0].anchor_hints == []

    raw_action = {
        "action_type": "CALL_TOOL",
        "thought": None,
        "skill_id": "functions.memory_retrieve",
        "arguments": None,
        "summary": None,
    }
    action = ExecutorAction.model_validate(_normalize_action_dict(raw_action))
    assert action.skill_id == "memory_retrieve"
    assert action.arguments == {}
    assert action.thought == ""
    assert action.summary == ""


def test_openai_compatible_client_parses_fenced_json_and_tracks_usage() -> None:
    class _FakeUsage:
        prompt_tokens = 120
        completion_tokens = 35

    class _FakeMessage:
        def __init__(self, content: str) -> None:
            self.content = content

    class _FakeChoice:
        def __init__(self, content: str) -> None:
            self.message = _FakeMessage(content)

    class _FakeResp:
        def __init__(self, content: str) -> None:
            self.choices = [_FakeChoice(content)]
            self.usage = _FakeUsage()

    class _FakeCompletions:
        def create(self, **kwargs):
            if "response_format" in kwargs:
                raise ValueError("Unsupported parameter: response_format")
            if "Capability Domains" in kwargs["messages"][1]["content"]:
                return _FakeResp(
                    '```json\n{"plan_id": null, "rationale_summary": "Fix tests", '
                    '"steps": [{"step_id": "s1", "intent": "Run pytest", "expected_outcome": "See errors"}]}\n```'
                )
            return _FakeResp(
                '```json\n{"action_type": "CALL_TOOL", "skill_id": "functions.run_pytest_target", "arguments": null}\n```'
            )

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeOpenAI:
        chat = _FakeChat()

    client = OpenAICompatibleLLMClient(model="router-model", api_key="sk-test", base_url="http://localhost:20128/v1")
    client._client = _FakeOpenAI()

    plan = client.generate_plan("sys", "goal", "<ssm_state_briefing/>", ["run", "fs"])
    assert plan.plan_id.startswith("plan_")
    assert plan.steps[0].step_id == "s1"

    action = client.decide_executor_action(
        "sys",
        PlanStep(step_id="s1", intent="Run pytest", expected_outcome="Done"),
        "header",
        [{"type": "function", "function": {"name": "run_pytest_target"}}],
        [],
    )
    assert action.skill_id == "run_pytest_target"
    assert action.arguments == {}
    assert client.total_calls == 2
    assert client.usage_metadata == {"promptTokenCount": 240, "candidatesTokenCount": 70}
    assert client.base_url == "http://localhost:20128/v1"
