"""Unit tests for GeminiLLMClient response parsing and normalization (offline)."""

from __future__ import annotations

import json

from ssm_agent.agents.planner import (
    _normalize_action_dict,
    _normalize_plan_dict,
    extract_gemini_text,
)
from ssm_agent.core.types import ExecutionPlan, ExecutorAction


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
