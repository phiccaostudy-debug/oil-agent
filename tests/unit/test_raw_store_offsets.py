"""Unit tests for RawMemoryStore physical byte-offset precision and FTS5 anchor search (TC-1.1 .. TC-1.4)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ssm_agent.core.exceptions import PointerIntegrityError
from ssm_agent.core.types import EventType
from ssm_agent.memory import RawMemoryStore


def test_tc_1_1_unicode_and_windows_binary_offsets(tmp_path: Path) -> None:
    """TC-1.1: 1,000 mixed Vietnamese/emoji/Windows-path/JSON/float records dereference 100% identically."""
    store = RawMemoryStore(tmp_path)
    rng = random.Random(42)
    records_and_contents = []

    try:
        for i in range(1000):
            payload = {
                "idx": i,
                "vi": f"Cấu hình hệ thống bước {i}: kiểm tra kết nối tới máy chủ 🎯🚀✅",
                "win_path": rf"C:\Users\dev\project_{i % 17}\config_v2.yaml",
                "precision": "0.00004819273",
                "nested": {"retry_ms": 1250 + i, "flags": ["alpha", "tiếng_việt"]},
            }
            text = (
                f"Dòng 1: {json.dumps(payload, ensure_ascii=False)}\n"
                f"Dòng 2: Path=C:\\Users\\dev\\config_v2.yaml val=0.00004819273\r\n"
                f"Dòng 3: Emoji 🔥💡 #{i}"
            )
            rec = store.append(text, EventType.TOOL_OUTPUT, step_id=f"step_{i % 10}")
            records_and_contents.append((rec, text))

        sampled = rng.sample(records_and_contents, 200)
        for rec, original in sampled:
            recovered = store.dereference(rec.pointer, verify_checksum=True)
            assert recovered == original
    finally:
        store.close()


@settings(max_examples=25)
@given(
    chunks=st.lists(
        st.text(
            alphabet=st.characters(blacklist_categories=("Cs",)),
            min_size=1,
            max_size=180,
        ),
        min_size=1,
        max_size=15,
    )
)
def test_property_utf8_roundtrip_arbitrary_text(tmp_path_factory: pytest.TempPathFactory, chunks: list[str]) -> None:
    """Property-based verification across arbitrary Unicode strings including CRLF and multi-byte chars."""
    tmp_dir = tmp_path_factory.mktemp("prop_store")
    store = RawMemoryStore(tmp_dir)
    try:
        saved = [
            (store.append(c, EventType.SYSTEM_NOTE), c)
            for c in chunks
        ]
        for rec, orig in saved:
            assert store.dereference(rec.pointer, verify_checksum=True) == orig
    finally:
        store.close()


def test_tc_1_2_tamper_detection_raises_integrity_error(tmp_path: Path) -> None:
    """TC-1.2: Modifying 1 byte in raw_memory.jsonl triggers PointerIntegrityError."""
    store = RawMemoryStore(tmp_path)
    try:
        rec = store.append("Critical secret value: 1492038.75", EventType.TOOL_OUTPUT)
        log_file = Path(rec.pointer.file_path)

        # Flip 1 byte inside the payload range on disk
        data = bytearray(log_file.read_bytes())
        target_pos = rec.pointer.byte_offset + 5
        data[target_pos] = data[target_pos] ^ 0x01
        log_file.write_bytes(bytes(data))

        with pytest.raises(PointerIntegrityError):
            store.dereference(rec.pointer, verify_checksum=True)
    finally:
        store.close()


def test_tc_1_3_segmented_sub_pointers_no_disk_duplication(tmp_path: Path) -> None:
    """TC-1.3: 50KB log via append_segmented creates exact sub-pointers without duplicating disk bytes."""
    store = RawMemoryStore(tmp_path)
    try:
        lines = [
            f"[{i:04d}] Dữ liệu nhật ký hệ thống bước kiểm tra C:\\srv\\node_{i}.log — val={i * 0.125:.3f}\n"
            for i in range(600)
        ]
        big_log = "".join(lines)
        raw_byte_len = len(big_log.encode("utf-8"))
        assert raw_byte_len > 45_000

        root_rec, sub_recs = store.append_segmented(
            big_log,
            EventType.TOOL_OUTPUT,
            max_segment_bytes=2048,
            overlap_lines=2,
        )
        assert len(sub_recs) > 10
        assert store.dereference(root_rec.pointer, verify_checksum=True) == big_log

        for sub in sub_recs:
            assert sub.pointer.parent_chunk_id == root_rec.chunk_id
            assert sub.pointer.byte_length <= 2048
            sub_str = store.dereference(sub.pointer, verify_checksum=True)
            assert sub_str in big_log

        # Verify no payload duplication on disk (only header + 1x raw payload)
        disk_size = Path(root_rec.pointer.file_path).stat().st_size
        assert disk_size < raw_byte_len + 1024
    finally:
        store.close()


def test_tc_1_4_symbolic_anchor_search(tmp_path: Path) -> None:
    """TC-1.4: search_anchors finds chunk with ECONNREFUSED, port 5432, and cfg_prod.toml at Top-1."""
    store = RawMemoryStore(tmp_path)
    try:
        for i in range(25):
            store.append(f"Routine heartbeat OK worker={i} latency=12ms", EventType.SYSTEM_NOTE)

        needle = store.append(
            "Database dial failed: ECONNREFUSED on port 5432 while loading cfg_prod.toml",
            EventType.ERROR_EVENT,
        )

        for i in range(25):
            store.append(f"Cache warm complete shard={i}", EventType.TOOL_OUTPUT)

        scores = store.search_anchors("ECONNREFUSED port 5432 cfg_prod.toml")
        assert scores
        top_chunk_id = next(iter(scores.keys()))
        assert top_chunk_id == needle.chunk_id
    finally:
        store.close()
