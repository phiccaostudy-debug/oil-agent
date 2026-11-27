"""Built-in memory retrieval tools (memory_retrieve is always pinned)."""

from __future__ import annotations

from typing import Any

from ssm_agent.core.types import SkillDescriptor
from ssm_agent.memory.raw_store import RawMemoryStore
from ssm_agent.routing.skill_router import SkillRouter
from ssm_agent.ssm.context_engine import SSMContextEngine


def register_builtin_memory_skills(
    skill_router: SkillRouter,
    ssm_engine: SSMContextEngine,
    raw_store: RawMemoryStore,
) -> None:
    """Đăng ký bộ công cụ truy xuất ký ức gốc không mất mát (is_pinned=True cho memory_retrieve)."""

    def _handle_memory_retrieve(args: dict[str, Any]) -> str:
        query = str(args.get("query", ""))
        raw_hints = args.get("anchor_hints") or []
        anchor_hints = [str(h) for h in raw_hints] if isinstance(raw_hints, list) else [str(raw_hints)]
        top_k = int(args.get("top_k", 4))
        chunks = ssm_engine.retrieve_on_demand(
            query=query,
            anchor_hints=anchor_hints,
            top_k=top_k,
        )
        if not chunks:
            return "No matching records found in RawMemoryStore."
        lines: list[str] = []
        for c in chunks:
            ptr = c.record.pointer
            lines.append(
                f"[ptr:{ptr.chunk_id}@{ptr.byte_offset}..{ptr.byte_offset + ptr.byte_length} "
                f"score={c.total_score:.3f} verified={c.verified_integrity}]\n{c.exact_content}"
            )
        return "\n---\n".join(lines)

    def _handle_memory_inspect_window(args: dict[str, Any]) -> str:
        chunk_id = str(args["chunk_id"])
        before = int(args.get("before", 1))
        after = int(args.get("after", 1))
        window = raw_store.dereference_window(chunk_id=chunk_id, before=before, after=after)
        return "\n---\n".join(
            f"[ptr:{rec.chunk_id}@{rec.pointer.byte_offset}..{rec.pointer.byte_offset + rec.pointer.byte_length}]\n{txt}"
            for rec, txt in window
        )

    skill_router.register_skill(
        SkillDescriptor(
            skill_id="memory_retrieve",
            name="memory_retrieve",
            description=(
                "Retrieve exact verbatim slices (numbers, variable names, file paths, full logs) "
                "from RawMemoryStore via SSM State-to-Offset Pointer indexing."
            ),
            when_to_use="Whenever exact values, configuration paths, or full details behind a pointer are needed.",
            preconditions=("Need verbatim historical details", "Resolve truncated tool output"),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language or symbol query"},
                    "anchor_hints": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Exact variable names, filenames, numbers, or error codes",
                    },
                    "top_k": {"type": "integer", "default": 4},
                },
                "required": ["query"],
            },
            safety_tier="READ_ONLY",
            is_pinned=True,
        ),
        _handle_memory_retrieve,
    )

    skill_router.register_skill(
        SkillDescriptor(
            skill_id="memory_inspect_window",
            name="memory_inspect_window",
            description="Inspect neighboring raw memory records before and after a specific chunk_id.",
            when_to_use="When you already have a chunk_id pointer and want surrounding chronological context.",
            preconditions=("Have an existing chunk_id",),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "before": {"type": "integer", "default": 1},
                    "after": {"type": "integer", "default": 1},
                },
                "required": ["chunk_id"],
            },
            safety_tier="READ_ONLY",
            is_pinned=False,
        ),
        _handle_memory_inspect_window,
    )
