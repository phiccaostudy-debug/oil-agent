"""Salience-guided extractive tool output distillation preserving verbatim pointers."""

from __future__ import annotations

import re
from typing import Sequence

import torch.nn.functional as F

from ssm_agent.core.protocols import TextEmbedder
from ssm_agent.core.types import MemoryRecord
from ssm_agent.memory.anchor_extractor import extract_anchors
from ssm_agent.memory.raw_store import estimate_token_count

_ERROR_LINE_RE = re.compile(
    r"(?:Error|Exception|Failure|Timeout|CRITICAL|FATAL|Traceback|ECONNREFUSED|LockNotAvailable|line \d+|:\d+\b)",
    flags=re.IGNORECASE,
)


def _score_line(line: str, goal_keywords: set[str]) -> float:
    score = 0.0
    if _ERROR_LINE_RE.search(line):
        score += 5.0
    anc = extract_anchors(line)
    score += 0.8 * len(anc.error_codes) + 0.5 * len(anc.file_paths) + 0.3 * len(anc.numbers)
    line_words = {w.lower() for w in re.findall(r"[A-Za-z0-9_]{3,}", line)}
    overlap = len(line_words & goal_keywords)
    score += 0.6 * overlap
    return score


def distill_tool_output(
    raw_text: str,
    root_record: MemoryRecord,
    sub_records: Sequence[MemoryRecord],
    sub_texts: Sequence[str],
    saliences: Sequence[float],
    step_goal: str,
    embedder: TextEmbedder,
    distill_token_budget: int = 350,
) -> str:
    """
    Chưng cất đầu ra công cụ thô thành lát cắt trích xuất nguyên bản (zero paraphrase)
    gắn nhãn [ptr: chunk_id @ start..end] và nằm gọn trong distill_token_budget.
    """
    root_ptr = root_record.pointer
    root_end = root_ptr.byte_offset + root_ptr.byte_length
    header = f"[ptr:{root_record.chunk_id}@{root_ptr.byte_offset}..{root_end}]"

    if not raw_text.strip():
        return f"{header} (empty tool output)"

    full_candidate = f"{header}\n{raw_text}"
    if estimate_token_count(full_candidate) <= distill_token_budget:
        return full_candidate

    goal_keywords = {w.lower() for w in re.findall(r"[A-Za-z0-9_]{3,}", step_goal)}

    # Compute semantic similarity of sub-chunks to step_goal
    if sub_texts:
        embs = embedder.encode_texts([step_goal, *sub_texts])
        goal_emb = embs[0]
        sub_embs = embs[1:]
        sem_sims = (sub_embs @ goal_emb).tolist()
    else:
        sem_sims = []

    ranked_indices: list[tuple[int, float]] = []
    n_subs = len(sub_records)
    for j in range(n_subs):
        sal = saliences[j] if j < len(saliences) else 0.0
        sim = sem_sims[j] if j < len(sem_sims) else 0.0
        rec = sub_records[j]
        txt = sub_texts[j]
        has_err = 1.0 if (rec.anchors.error_codes or _ERROR_LINE_RE.search(txt)) else 0.0
        is_last = 1.0 if j == n_subs - 1 else 0.0
        score = 1.2 * sal + 0.8 * max(0.0, sim) + 2.5 * has_err + 0.35 * is_last
        ranked_indices.append((j, score))

    ranked_indices.sort(key=lambda kv: kv[1], reverse=True)
    chosen_idxs = sorted(idx for idx, _ in ranked_indices[:4])

    # Extract highest-scoring verbatim lines from chosen segments
    selected_blocks: list[str] = []
    omitted_marker = (
        f"... [omitted verbose output; stored verbatim at "
        f"ptr={root_record.chunk_id}@{root_ptr.byte_offset}..{root_end} — use memory_retrieve for details] ..."
    )

    candidate_lines: list[tuple[float, int, str, str]] = []
    global_order = 0
    for seg_idx in chosen_idxs:
        rec = sub_records[seg_idx]
        seg_ptr = rec.pointer
        seg_label = f"[ptr:{rec.chunk_id}@{seg_ptr.byte_offset}..{seg_ptr.byte_offset + seg_ptr.byte_length}]"
        seg_lines = sub_texts[seg_idx].splitlines()
        seg_sal = saliences[seg_idx] if seg_idx < len(saliences) else 0.0

        for line_i, line in enumerate(seg_lines):
            stripped = line.rstrip()
            if not stripped:
                continue
            l_score = _score_line(stripped, goal_keywords) + 0.5 * seg_sal
            # Slight bonus for head and tail lines
            if seg_idx == chosen_idxs[0] and line_i == 0:
                l_score += 0.4
            if seg_idx == chosen_idxs[-1] and line_i >= len(seg_lines) - 2:
                l_score += 1.0
            candidate_lines.append((l_score, global_order, seg_label, stripped[:260]))
            global_order += 1

    # Always keep highest-scoring lines, then sort back into chronological order
    candidate_lines.sort(key=lambda item: item[0], reverse=True)
    picked: list[tuple[int, str, str]] = []
    budget_for_lines = max(32, distill_token_budget - estimate_token_count(omitted_marker) - 18)
    used = 0

    for _, order_id, seg_label, line_txt in candidate_lines:
        line_cost = estimate_token_count(line_txt) + 4
        if picked and used + line_cost > budget_for_lines:
            continue
        picked.append((order_id, seg_label, line_txt))
        used += line_cost
        if used >= budget_for_lines:
            break

    picked.sort(key=lambda item: item[0])

    last_label = None
    for _, seg_label, line_txt in picked:
        if seg_label != last_label:
            selected_blocks.append(f"{seg_label} {line_txt}")
            last_label = seg_label
        else:
            selected_blocks.append(line_txt)

    if len(picked) < len(candidate_lines) or len(chosen_idxs) < n_subs:
        selected_blocks.append(omitted_marker)

    result = "\n".join(selected_blocks)
    # Hard safety trim if line count slightly pushed over budget
    while estimate_token_count(result) > distill_token_budget and len(selected_blocks) > 2:
        # Remove lowest-priority non-marker line (prefer dropping early context over final error line)
        selected_blocks.pop(0)
        result = "\n".join(selected_blocks)

    return result
