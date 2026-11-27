"""Structural protocols for pluggable embedders, SSM backbones, tools, and LLM clients."""

from __future__ import annotations

from typing import Any, Callable, Protocol, Sequence

import torch

from .types import ExecutionPlan, ExecutorAction, PlanStep, StepExecutionOutcome


class TextEmbedder(Protocol):
    @property
    def embedding_dim(self) -> int: ...

    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        """Trả về tensor float32 L2-normalized có shape [len(texts), embedding_dim]."""
        ...


class SelectiveSSMBackbone(Protocol):
    @property
    def d_model(self) -> int: ...

    @property
    def d_state(self) -> int: ...

    @property
    def num_layers(self) -> int: ...

    def init_state(self) -> torch.Tensor:
        """Khởi tạo trạng thái rỗng shape [num_layers, d_model, d_state]."""
        ...

    def step(
        self,
        x_t: torch.Tensor,
        prev_layer_states: torch.Tensor,
        novelty_prior: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Thực thi 1 bước đệ quy O(1) cho vector sự kiện x_t shape [d_model].
        Returns:
            y_t: Vector đầu ra tầng cuối shape [d_model]
            next_layer_states: Trạng thái mới shape [num_layers, d_model, d_state]
            last_a_bar: Hệ số suy giảm tầng cuối shape [d_model, d_state]
            last_write_term: Hạng tử ghi B_bar_t * x_t tầng cuối shape [d_model, d_state]
        """
        ...


ToolCallable = Callable[[dict[str, Any]], str | dict[str, Any]]


class LLMClient(Protocol):
    """Giao diện trừu tượng cho các LLM Planner và Executor."""

    def generate_plan(
        self,
        system_prompt: str,
        user_goal: str,
        briefing_xml: str,
        capability_domains: Sequence[str],
    ) -> ExecutionPlan: ...

    def decide_executor_action(
        self,
        system_prompt: str,
        step: PlanStep,
        plan_header: str,
        unlocked_tool_schemas: Sequence[dict[str, Any]],
        scratchpad: Sequence[dict[str, Any]],
    ) -> ExecutorAction: ...

    def synthesize_final_response(
        self,
        user_input: str,
        briefing_xml: str,
        step_outcomes: Sequence[StepExecutionOutcome],
    ) -> str: ...
