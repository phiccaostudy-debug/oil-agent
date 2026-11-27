"""Lossless append-only binary-offset RawMemoryStore with SQLite WAL + FTS5 catalog."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

from ssm_agent.core.exceptions import PointerIntegrityError, PointerNotFoundError
from ssm_agent.core.types import (
    AnchorMetadata,
    ByteSpanPointer,
    EventType,
    MemoryRecord,
)

from .anchor_extractor import extract_anchors
from .segmenter import compute_utf8_byte_segments

_FTS_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def estimate_token_count(text: str) -> int:
    """Bộ ước lượng token bảo thủ (không cần gọi tokenizer mạng ngoài)."""
    if not text:
        return 0
    return max(len(text.split()), (len(text) + 3) // 4)


def _anchors_to_dict(anchors: AnchorMetadata) -> dict[str, list[str]]:
    return {
        "file_paths": list(anchors.file_paths),
        "identifiers": list(anchors.identifiers),
        "numbers": list(anchors.numbers),
        "error_codes": list(anchors.error_codes),
        "urls": list(anchors.urls),
    }


def _anchors_from_dict(data: dict[str, Any]) -> AnchorMetadata:
    return AnchorMetadata(
        file_paths=tuple(data.get("file_paths", ())),
        identifiers=tuple(data.get("identifiers", ())),
        numbers=tuple(data.get("numbers", ())),
        error_codes=tuple(data.get("error_codes", ())),
        urls=tuple(data.get("urls", ())),
    )


def _anchors_to_search_text(anchors: AnchorMetadata) -> str:
    tokens = (
        list(anchors.file_paths)
        + list(anchors.identifiers)
        + list(anchors.numbers)
        + list(anchors.error_codes)
        + list(anchors.urls)
    )
    return " ".join(tokens)


class RawMemoryStore:
    """
    Bộ lưu trữ sự kiện thô bất biến (Append-Only Binary JSONL + SQLite WAL Pointer Catalog).
    Đảm bảo giải tham chiếu O(1) chính xác tuyệt đối tới từng byte gốc.
    """

    def __init__(
        self,
        storage_dir: Path,
        log_filename: str = "raw_memory.jsonl",
        catalog_filename: str = "pointer_catalog.sqlite",
    ) -> None:
        self._storage_dir = Path(storage_dir)
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = self._storage_dir / log_filename
        self._catalog_path = self._storage_dir / catalog_filename
        self._lock = threading.RLock()

        if not self._log_path.exists():
            with open(self._log_path, "ab"):
                pass

        self._conn = sqlite3.connect(str(self._catalog_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seq_counter = self._load_max_sequence()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_records (
                    chunk_id TEXT PRIMARY KEY,
                    sequence_num INTEGER NOT NULL,
                    timestamp_utc REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    step_id TEXT,
                    file_path TEXT NOT NULL,
                    byte_offset INTEGER NOT NULL,
                    byte_length INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    parent_chunk_id TEXT,
                    anchors_json TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    raw_preview TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_seq ON memory_records(sequence_num);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_parent ON memory_records(parent_chunk_id);"
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_anchors_fts USING fts5(
                    chunk_id UNINDEXED,
                    anchors_text,
                    raw_preview
                );
                """
            )

    def _load_max_sequence(self) -> int:
        row = self._conn.execute("SELECT MAX(sequence_num) AS m FROM memory_records;").fetchone()
        if row is None or row["m"] is None:
            return 0
        return int(row["m"])

    def _next_chunk_id(self, seq: int) -> str:
        suffix = uuid.uuid4().hex[:6]
        return f"chk_{seq:06d}_{suffix}"

    def _write_raw_frame(
        self,
        chunk_id: str,
        seq: int,
        ts: float,
        event_type: EventType,
        step_id: str | None,
        payload_bytes: bytes,
        sha256_hex: str,
        extra_meta: dict[str, Any] | None = None,
    ) -> int:
        """Ghi header JSON + payload bytes nguyên bản ở chế độ nhị phân và trả về payload byte_offset."""
        header_obj = {
            "record_header": 1,
            "chunk_id": chunk_id,
            "seq": seq,
            "ts": ts,
            "event_type": str(event_type),
            "step_id": step_id,
            "payload_bytes": len(payload_bytes),
            "sha256": sha256_hex,
            "meta": extra_meta or {},
        }
        header_bytes = (
            json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")

        start_pos = os.path.getsize(self._log_path)
        payload_offset = start_pos + len(header_bytes)
        with open(self._log_path, "ab") as f:
            f.write(header_bytes)
            f.write(payload_bytes)
            f.write(b"\n")
            f.flush()
        return payload_offset

    def _insert_record_sql(self, record: MemoryRecord) -> None:
        anchors_json = json.dumps(_anchors_to_dict(record.anchors), ensure_ascii=False)
        anchors_text = _anchors_to_search_text(record.anchors)
        self._conn.execute(
            """
            INSERT INTO memory_records (
                chunk_id, sequence_num, timestamp_utc, event_type, step_id,
                file_path, byte_offset, byte_length, sha256, parent_chunk_id,
                anchors_json, token_count, raw_preview
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                record.chunk_id,
                record.sequence_num,
                record.timestamp_utc,
                str(record.event_type),
                record.step_id,
                record.pointer.file_path,
                record.pointer.byte_offset,
                record.pointer.byte_length,
                record.pointer.sha256,
                record.pointer.parent_chunk_id,
                anchors_json,
                record.token_count,
                record.raw_preview,
            ),
        )
        self._conn.execute(
            "INSERT INTO memory_anchors_fts (chunk_id, anchors_text, raw_preview) VALUES (?, ?, ?);",
            (record.chunk_id, anchors_text, record.raw_preview),
        )

    def _row_to_record(self, row: sqlite3.Row) -> MemoryRecord:
        pointer = ByteSpanPointer(
            chunk_id=row["chunk_id"],
            file_path=row["file_path"],
            byte_offset=int(row["byte_offset"]),
            byte_length=int(row["byte_length"]),
            sha256=row["sha256"],
            parent_chunk_id=row["parent_chunk_id"],
        )
        anchors = _anchors_from_dict(json.loads(row["anchors_json"]))
        return MemoryRecord(
            chunk_id=row["chunk_id"],
            sequence_num=int(row["sequence_num"]),
            timestamp_utc=float(row["timestamp_utc"]),
            event_type=EventType(row["event_type"]),
            step_id=row["step_id"],
            pointer=pointer,
            anchors=anchors,
            token_count=int(row["token_count"]),
            raw_preview=row["raw_preview"],
        )

    def append(
        self,
        content: str,
        event_type: EventType,
        step_id: str | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        with self._lock:
            self._seq_counter += 1
            seq = self._seq_counter
            chunk_id = self._next_chunk_id(seq)
            ts = time.time()
            payload_bytes = content.encode("utf-8")
            sha256_hex = hashlib.sha256(payload_bytes).hexdigest()

            byte_offset = self._write_raw_frame(
                chunk_id=chunk_id,
                seq=seq,
                ts=ts,
                event_type=event_type,
                step_id=step_id,
                payload_bytes=payload_bytes,
                sha256_hex=sha256_hex,
                extra_meta=extra_meta,
            )

            pointer = ByteSpanPointer(
                chunk_id=chunk_id,
                file_path=str(self._log_path),
                byte_offset=byte_offset,
                byte_length=len(payload_bytes),
                sha256=sha256_hex,
                parent_chunk_id=None,
            )
            anchors = extract_anchors(content)
            record = MemoryRecord(
                chunk_id=chunk_id,
                sequence_num=seq,
                timestamp_utc=ts,
                event_type=event_type,
                step_id=step_id,
                pointer=pointer,
                anchors=anchors,
                token_count=estimate_token_count(content),
                raw_preview=content[:160].replace("\n", " "),
            )
            with self._conn:
                self._insert_record_sql(record)
            return record

    def append_segmented(
        self,
        content: str,
        event_type: EventType,
        step_id: str | None = None,
        max_segment_bytes: int = 2048,
        overlap_lines: int = 2,
    ) -> tuple[MemoryRecord, list[MemoryRecord]]:
        with self._lock:
            self._seq_counter += 1
            root_seq = self._seq_counter
            root_id = self._next_chunk_id(root_seq)
            ts = time.time()
            payload_bytes = content.encode("utf-8")
            root_sha = hashlib.sha256(payload_bytes).hexdigest()

            root_offset = self._write_raw_frame(
                chunk_id=root_id,
                seq=root_seq,
                ts=ts,
                event_type=event_type,
                step_id=step_id,
                payload_bytes=payload_bytes,
                sha256_hex=root_sha,
                extra_meta={"segmented": len(payload_bytes) > max_segment_bytes},
            )

            root_pointer = ByteSpanPointer(
                chunk_id=root_id,
                file_path=str(self._log_path),
                byte_offset=root_offset,
                byte_length=len(payload_bytes),
                sha256=root_sha,
                parent_chunk_id=None,
            )
            root_record = MemoryRecord(
                chunk_id=root_id,
                sequence_num=root_seq,
                timestamp_utc=ts,
                event_type=event_type,
                step_id=step_id,
                pointer=root_pointer,
                anchors=extract_anchors(content),
                token_count=estimate_token_count(content),
                raw_preview=content[:160].replace("\n", " "),
            )

            if len(payload_bytes) <= max_segment_bytes:
                with self._conn:
                    self._insert_record_sql(root_record)
                return root_record, [root_record]

            segments = compute_utf8_byte_segments(
                content,
                max_segment_bytes=max_segment_bytes,
                overlap_lines=overlap_lines,
            )
            sub_records: list[MemoryRecord] = []
            with self._conn:
                self._insert_record_sql(root_record)
                for idx, (rel_off, seg_len, seg_text) in enumerate(segments):
                    self._seq_counter += 1
                    sub_seq = self._seq_counter
                    sub_id = f"{root_id}#s{idx:03d}"
                    seg_bytes = seg_text.encode("utf-8")
                    seg_sha = hashlib.sha256(seg_bytes).hexdigest()
                    sub_ptr = ByteSpanPointer(
                        chunk_id=sub_id,
                        file_path=str(self._log_path),
                        byte_offset=root_offset + rel_off,
                        byte_length=seg_len,
                        sha256=seg_sha,
                        parent_chunk_id=root_id,
                    )
                    sub_rec = MemoryRecord(
                        chunk_id=sub_id,
                        sequence_num=sub_seq,
                        timestamp_utc=ts,
                        event_type=event_type,
                        step_id=step_id,
                        pointer=sub_ptr,
                        anchors=extract_anchors(seg_text),
                        token_count=estimate_token_count(seg_text),
                        raw_preview=seg_text[:160].replace("\n", " "),
                    )
                    self._insert_record_sql(sub_rec)
                    sub_records.append(sub_rec)

            return root_record, sub_records

    def dereference(
        self,
        pointer: ByteSpanPointer,
        verify_checksum: bool = True,
    ) -> str:
        target_path = Path(pointer.file_path)
        if not target_path.exists():
            raise PointerNotFoundError(f"Memory log file not found: {target_path}")

        with open(target_path, "rb") as f:
            f.seek(pointer.byte_offset)
            raw_bytes = f.read(pointer.byte_length)

        if len(raw_bytes) != pointer.byte_length:
            raise PointerIntegrityError(
                f"Short read for {pointer.chunk_id}: expected {pointer.byte_length} bytes, got {len(raw_bytes)}"
            )

        if verify_checksum:
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha != pointer.sha256:
                raise PointerIntegrityError(
                    f"SHA-256 mismatch for {pointer.chunk_id}: expected {pointer.sha256}, got {actual_sha}"
                )

        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PointerIntegrityError(
                f"UTF-8 decode failure for {pointer.chunk_id} at offset {pointer.byte_offset}: {exc}"
            ) from exc

    def dereference_window(
        self,
        chunk_id: str,
        before: int = 1,
        after: int = 1,
    ) -> list[tuple[MemoryRecord, str]]:
        target = self.get_record(chunk_id)
        if target is None:
            raise PointerNotFoundError(f"Unknown chunk_id: {chunk_id}")

        with self._lock:
            if target.pointer.parent_chunk_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM memory_records WHERE parent_chunk_id IS NULL ORDER BY sequence_num ASC;"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM memory_records WHERE parent_chunk_id = ? ORDER BY sequence_num ASC;",
                    (target.pointer.parent_chunk_id,),
                ).fetchall()

        idx = next((i for i, r in enumerate(rows) if r["chunk_id"] == chunk_id), None)
        if idx is None:
            return [(target, self.dereference(target.pointer))]

        start = max(0, idx - max(0, before))
        end = min(len(rows), idx + max(0, after) + 1)
        result: list[tuple[MemoryRecord, str]] = []
        for row in rows[start:end]:
            rec = self._row_to_record(row)
            result.append((rec, self.dereference(rec.pointer)))
        return result

    def search_anchors(
        self,
        query: str,
        anchor_hints: Sequence[str] | None = None,
        limit: int = 32,
    ) -> dict[str, float]:
        hints_list = list(anchor_hints or ())
        combined = " ".join([query, *hints_list]).strip()
        if not combined:
            return {}

        tokens = _FTS_TOKEN_RE.findall(combined)
        unique_tokens = list(dict.fromkeys(t for t in tokens if len(t) >= 2))
        if not unique_tokens:
            return {}

        fts_expr = " OR ".join(f'"{tok}"' for tok in unique_tokens[:24])
        raw_scores: dict[str, float] = {}

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    f.chunk_id,
                    -bm25(memory_anchors_fts) AS bm25_score,
                    m.anchors_json,
                    m.raw_preview
                FROM memory_anchors_fts AS f
                JOIN memory_records AS m ON m.chunk_id = f.chunk_id
                WHERE memory_anchors_fts MATCH ?
                ORDER BY bm25(memory_anchors_fts) ASC
                LIMIT ?;
                """,
                (fts_expr, max(limit * 3, 64)),
            ).fetchall()

        query_lower = query.lower()
        hint_lowers = [h.lower() for h in hints_list if h.strip()]

        for row in rows:
            cid = str(row["chunk_id"])
            score = max(0.0, float(row["bm25_score"]))
            anchors_dict = json.loads(row["anchors_json"])
            all_anchors = [
                str(a)
                for vals in anchors_dict.values()
                for a in vals
            ]
            exact_bonus = 0.0
            for anchor in all_anchors:
                a_low = anchor.lower()
                if a_low in query_lower:
                    exact_bonus += 2.0
                for h_low in hint_lowers:
                    if h_low == a_low or h_low in a_low or a_low in h_low:
                        exact_bonus += 3.0
            # Also check literal hint match in raw_preview
            preview_low = str(row["raw_preview"]).lower()
            for h_low in hint_lowers:
                if h_low in preview_low:
                    exact_bonus += 1.5
            raw_scores[cid] = score + exact_bonus

        if not raw_scores:
            return {}

        max_score = max(raw_scores.values()) or 1.0
        sorted_items = sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        return {cid: min(1.0, val / max_score) for cid, val in sorted_items}

    def get_record(self, chunk_id: str) -> MemoryRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memory_records WHERE chunk_id = ?;",
                (chunk_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def count_records(self, top_level_only: bool = True) -> int:
        with self._lock:
            if top_level_only:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM memory_records WHERE parent_chunk_id IS NULL;"
                ).fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) AS c FROM memory_records;").fetchone()
        return int(row["c"]) if row is not None else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()
