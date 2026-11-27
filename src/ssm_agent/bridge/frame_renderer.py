"""Deterministic Cognitive Frame Renderer: Latent SSM state -> bounded XML briefing."""

from __future__ import annotations

import math
from html import escape
from typing import Sequence

from ssm_agent.core.types import ByteSpanPointer, CompressedStateBriefing


def _conservative_token_estimate(text: str) -> int:
    if not text:
        return 0
    return max(len(text.split()), math.ceil(len(text) / 3.5))


class CognitiveFrameRenderer:
    """
    Kết xuất khối XML <ssm_state_briefing> cô đọng từ trạng thái ẩn h_t và Active Sketch.
    Tuyệt đối không dùng LLM sinh lại văn bản để bảo đảm zero-hallucination.
    """

    def render(
        self,
        step: int,
        total_raw_records: int,
        surprise_score: float,
        active_goal_digest: str,
        goal_pointer: ByteSpanPointer | None,
        trajectory_items: Sequence[tuple[str, float, str, ByteSpanPointer, str]],
        anomaly_items: Sequence[tuple[str, float, ByteSpanPointer, str]],
        token_budget: int = 800,
    ) -> CompressedStateBriefing:
        """
        trajectory_items: [(chunk_id, survival, event_type_str, pointer, snippet), ...]
        anomaly_items: [(chunk_id, surprise, pointer, snippet), ...]
        """
        goal_snippet = active_goal_digest.strip().replace("\n", " ")[:220]
        if goal_pointer is not None:
            goal_ref = f"[ptr:{goal_pointer.chunk_id}@{goal_pointer.byte_offset}..{goal_pointer.byte_offset + goal_pointer.byte_length}] "
        else:
            goal_ref = ""
        goal_line = f"{goal_ref}{goal_snippet}"

        traj_list = list(trajectory_items)
        anom_list = list(anomaly_items)
        snippet_cap = 160

        while True:
            traj_lines: list[str] = []
            traj_xml_nodes: list[str] = []
            anom_lines: list[str] = []
            anom_xml_nodes: list[str] = []
            pointers: list[ByteSpanPointer] = []
            seen_ptrs: set[str] = set()

            if goal_pointer is not None:
                pointers.append(goal_pointer)
                seen_ptrs.add(goal_pointer.chunk_id)

            for cid, surv, ev_type, ptr, snip in traj_list:
                clean_snip = snip.strip().replace("\n", " ")[:snippet_cap]
                end_off = ptr.byte_offset + ptr.byte_length
                line = f"[ptr:{cid}@{ptr.byte_offset}..{end_off}] ({ev_type}, surv={surv:.2f}) {clean_snip}"
                traj_lines.append(line)
                traj_xml_nodes.append(
                    f'    <node id="{escape(cid)}" survival="{surv:.2f}" type="{escape(ev_type)}">'
                    f"[ptr:{escape(cid)}@{ptr.byte_offset}..{end_off}] {escape(clean_snip)}</node>"
                )
                if cid not in seen_ptrs:
                    pointers.append(ptr)
                    seen_ptrs.add(cid)

            for cid, anom_score, ptr, snip in anom_list:
                clean_snip = snip.strip().replace("\n", " ")[:snippet_cap]
                end_off = ptr.byte_offset + ptr.byte_length
                line = f"[ptr:{cid}@{ptr.byte_offset}..{end_off}] (surprise={anom_score:.2f}) {clean_snip}"
                anom_lines.append(line)
                anom_xml_nodes.append(
                    f'    <anomaly id="{escape(cid)}" surprise="{anom_score:.2f}">'
                    f"[ptr:{escape(cid)}@{ptr.byte_offset}..{end_off}] {escape(clean_snip)}</anomaly>"
                )
                if cid not in seen_ptrs:
                    pointers.append(ptr)
                    seen_ptrs.add(cid)

            parts = [
                f'<ssm_state_briefing step="{step}" raw_records="{total_raw_records}" surprise="{surprise_score:.2f}">',
                f"  <active_goal>{escape(goal_line)}</active_goal>",
            ]
            if anom_xml_nodes:
                parts.append("  <salient_anomalies>")
                parts.extend(anom_xml_nodes)
                parts.append("  </salient_anomalies>")
            parts.append("  <causal_trajectory>")
            parts.extend(traj_xml_nodes)
            parts.append("  </causal_trajectory>")
            parts.append(
                "  <note>Exact bytes live in RawMemoryStore; Executor uses memory_retrieve for verbatim details.</note>"
            )
            parts.append("</ssm_state_briefing>")
            rendered_xml = "\n".join(parts)

            tok_est = _conservative_token_estimate(rendered_xml)
            if tok_est <= token_budget:
                return CompressedStateBriefing(
                    step=step,
                    total_raw_records=total_raw_records,
                    active_goal_digest=goal_line,
                    causal_trajectory_lines=tuple(traj_lines),
                    salient_anomalies=tuple(anom_lines),
                    referenced_pointers=tuple(pointers),
                    surprise_score=surprise_score,
                    rendered_xml=rendered_xml,
                    token_estimate=tok_est,
                )

            # Trim systematically until strictly within token_budget
            if len(traj_list) > 2:
                traj_list.pop()
            elif len(anom_list) > 1:
                anom_list.pop()
            elif snippet_cap > 48:
                snippet_cap = max(48, snippet_cap - 32)
            elif len(traj_list) > 0:
                traj_list.pop()
            elif len(anom_list) > 0:
                anom_list.pop()
            else:
                goal_line = goal_line[: max(32, len(goal_line) // 2)]
                # Final safety break if token_budget is tiny
                if len(goal_line) <= 32:
                    return CompressedStateBriefing(
                        step=step,
                        total_raw_records=total_raw_records,
                        active_goal_digest=goal_line,
                        causal_trajectory_lines=tuple(traj_lines),
                        salient_anomalies=tuple(anom_lines),
                        referenced_pointers=tuple(pointers),
                        surprise_score=surprise_score,
                        rendered_xml=rendered_xml,
                        token_estimate=tok_est,
                    )
