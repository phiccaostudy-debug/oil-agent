"""Core domain data contracts for SMCA, strictly matching ARCHITECTURE.md Section 6.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field


class EventType(StrEnum):
    USER_INPUT = "USER_INPUT"
    PLAN_CREATED = "PLAN_CREATED"
    STEP_THOUGHT = "STEP_THOUGHT"
    TOOL_CALL = "TOOL_CALL"
    TOOL_OUTPUT = "TOOL_OUTPUT"
    ERROR_EVENT = "ERROR_EVENT"
    SYSTEM_NOTE = "SYSTEM_NOTE"


class NodeKind(StrEnum):
    MEMORY_CHUNK = "MEMORY_CHUNK"
    TOOL_SKILL = "TOOL_SKILL"


@dataclass(frozen=True, slots=True)
class ByteSpanPointer:
    """Con trỏ vật lý bất biến trỏ thẳng tới dải byte chính xác trong file nhớ thô."""

    chunk_id: str
    file_path: str
    byte_offset: int
    byte_length: int
    sha256: str
    parent_chunk_id: str | None = None


@dataclass(frozen=True, slots=True)
class AnchorMetadata:
    """Các neo ký hiệu chính xác được trích xuất tất định lúc ghi."""

    file_paths: tuple[str, ...] = ()
    identifiers: tuple[str, ...] = ()
    numbers: tuple[str, ...] = ()
    error_codes: tuple[str, ...] = ()
    urls: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """Metadata đại diện cho một đơn vị sự kiện đã lưu xuống RawMemoryStore."""

    chunk_id: str
    sequence_num: int
    timestamp_utc: float
    event_type: EventType
    step_id: str | None
    pointer: ByteSpanPointer
    anchors: AnchorMetadata
    token_count: int
    raw_preview: str


@dataclass(slots=True)
class SSMHiddenState:
    """Trạng thái ẩn đệ quy hiện hành của SSMContextEngine."""

    step: int
    layer_states: torch.Tensor
    active_sketch: dict[str, torch.Tensor] = field(default_factory=dict)
    last_salience: float = 0.0
    last_surprise_score: float = 0.0


@dataclass(frozen=True, slots=True)
class CompressedStateBriefing:
    """Ngữ cảnh siêu cô đọng xuất từ không gian ẩn SSM gửi cho LLM Planner."""

    step: int
    total_raw_records: int
    active_goal_digest: str
    causal_trajectory_lines: tuple[str, ...]
    salient_anomalies: tuple[str, ...]
    referenced_pointers: tuple[ByteSpanPointer, ...]
    surprise_score: float
    rendered_xml: str
    token_estimate: int


@dataclass(frozen=True, slots=True)
class RetrievedMemoryChunk:
    """Kết quả giải tham chiếu chính xác từ RawMemoryStore thông qua SSM."""

    record: MemoryRecord
    exact_content: str
    total_score: float
    semantic_score: float
    state_trajectory_score: float
    anchor_lexical_score: float
    verified_integrity: bool


@dataclass(frozen=True, slots=True)
class SkillDescriptor:
    """Đặc tả một công cụ/kỹ năng đăng ký vào không gian trạng thái thống nhất."""

    skill_id: str
    name: str
    description: str
    when_to_use: str
    preconditions: tuple[str, ...]
    parameters_json_schema: dict[str, Any]
    safety_tier: Literal["READ_ONLY", "WORKSPACE_WRITE", "EXTERNAL_SIDE_EFFECT"] = "READ_ONLY"
    is_pinned: bool = False
    schema_token_cost: int = 0


@dataclass(frozen=True, slots=True)
class RoutedSkill:
    """Kỹ năng được SSM mở khóa cho bước thực thi hiện tại."""

    descriptor: SkillDescriptor
    total_routing_score: float
    state_affinity_score: float
    intent_similarity_score: float


@dataclass(frozen=True, slots=True)
class DistilledToolOutput:
    """Đầu ra công cụ sau khi đã ghi vào RawMemoryStore, cập nhật h_t và chưng cất."""

    skill_id: str
    root_pointer: ByteSpanPointer
    sub_pointers: tuple[ByteSpanPointer, ...]
    distilled_text: str
    raw_byte_length: int
    distilled_token_count: int
    peak_salience: float
    peak_surprise: float
    triggered_replan_flag: bool


@dataclass(slots=True)
class UnifiedIndexNode:
    """Đỉnh biểu diễn chung cho cả MEMORY_CHUNK và TOOL_SKILL trên S^{d_route - 1}."""

    node_id: str
    node_kind: NodeKind
    semantic_key: torch.Tensor
    state_affinity_key: torch.Tensor
    salience: float
    created_step: int
    target_id: str


class PlanStep(BaseModel):
    """Một bước trong kế hoạch hành động do LLM Planner sinh ra."""

    step_id: str = Field(description="Mã định danh bước, VD: step_1")
    intent: str = Field(description="Mục tiêu cụ thể của bước này để định tuyến Skill & Memory")
    expected_outcome: str = Field(description="Tiêu chí hoàn thành bước")
    anchor_hints: list[str] = Field(
        default_factory=list,
        description="Tên biến, file hoặc mã lỗi cần chú ý",
    )


class ExecutionPlan(BaseModel):
    """Kế hoạch tổng thể do LLM Planner tạo ra từ CompressedStateBriefing."""

    plan_id: str
    rationale_summary: str
    steps: list[PlanStep]


class ExecutorAction(BaseModel):
    """Hành động tiếp theo của LLM Executor trong vòng lặp ReAct cục bộ."""

    action_type: Literal[
        "CALL_TOOL",
        "RETRIEVE_MEMORY",
        "COMPLETE_STEP",
        "BLOCKED",
        "NEEDS_REPLAN",
    ]
    thought: str = ""
    skill_id: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""


@dataclass(frozen=True, slots=True)
class StepExecutionOutcome:
    """Kết quả thực thi một PlanStep bởi LLM Executor."""

    step_id: str
    status: Literal["COMPLETED", "BLOCKED", "NEEDS_REPLAN"]
    executor_summary: str
    invoked_skills: tuple[str, ...]
    produced_pointers: tuple[ByteSpanPointer, ...]
    max_surprise_observed: float


@dataclass(frozen=True, slots=True)
class AgentTurnResult:
    """Kết quả hoàn chỉnh của một lượt tương tác khép kín."""

    final_response: str
    executed_plans: tuple[ExecutionPlan, ...]
    step_outcomes: tuple[StepExecutionOutcome, ...]
    final_ssm_step: int
    replan_count: int
