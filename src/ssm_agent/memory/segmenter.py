"""UTF-8 byte-exact segmentation preserving exact newline boundaries and overlap."""

from __future__ import annotations

import re

_LINE_SPLIT_RE = re.compile(r"[^\n]*\n|[^\n]+")


def _split_long_line_utf8(
    line: str,
    base_byte_offset: int,
    max_segment_bytes: int,
) -> list[tuple[int, int, str]]:
    """Chia một dòng vượt ngưỡng max_segment_bytes theo đúng ranh giới ký tự UTF-8."""
    segments: list[tuple[int, int, str]] = []
    cur_chars: list[str] = []
    cur_bytes = 0
    seg_start_offset = base_byte_offset

    for ch in line:
        ch_len = len(ch.encode("utf-8"))
        if cur_chars and cur_bytes + ch_len > max_segment_bytes:
            seg_str = "".join(cur_chars)
            segments.append((seg_start_offset, cur_bytes, seg_str))
            seg_start_offset += cur_bytes
            cur_chars = [ch]
            cur_bytes = ch_len
        else:
            cur_chars.append(ch)
            cur_bytes += ch_len

    if cur_chars:
        seg_str = "".join(cur_chars)
        segments.append((seg_start_offset, cur_bytes, seg_str))
    return segments


def compute_utf8_byte_segments(
    content: str,
    max_segment_bytes: int = 2048,
    overlap_lines: int = 2,
) -> list[tuple[int, int, str]]:
    """
    Chia content thành các phân đoạn có byte_length <= max_segment_bytes
    và trả về danh sách (relative_byte_offset, byte_length, segment_str).
    Bảo đảm tuyệt đối không lệch byte trên ký tự đa byte (tiếng Việt, emoji) và CRLF.
    """
    if max_segment_bytes < 16:
        raise ValueError("max_segment_bytes must be >= 16")
    if not content:
        return [(0, 0, "")]

    raw_bytes = content.encode("utf-8")
    if len(raw_bytes) <= max_segment_bytes:
        return [(0, len(raw_bytes), content)]

    lines = _LINE_SPLIT_RE.findall(content)
    line_entries: list[tuple[int, int, str]] = []
    cursor = 0
    for line in lines:
        b_len = len(line.encode("utf-8"))
        if b_len <= max_segment_bytes:
            line_entries.append((cursor, b_len, line))
        else:
            line_entries.extend(_split_long_line_utf8(line, cursor, max_segment_bytes))
        cursor += b_len

    segments: list[tuple[int, int, str]] = []
    n = len(line_entries)
    i = 0
    while i < n:
        seg_start_byte = line_entries[i][0]
        seg_end_idx = i
        total_bytes = 0
        parts: list[str] = []

        while seg_end_idx < n:
            _, l_bytes, l_str = line_entries[seg_end_idx]
            if parts and total_bytes + l_bytes > max_segment_bytes:
                break
            parts.append(l_str)
            total_bytes += l_bytes
            seg_end_idx += 1

        seg_str = "".join(parts)
        segments.append((seg_start_byte, total_bytes, seg_str))

        if seg_end_idx >= n:
            break

        if overlap_lines > 0 and (seg_end_idx - i) > 1:
            next_i = max(i + 1, seg_end_idx - overlap_lines)
        else:
            next_i = seg_end_idx
        i = next_i

    return segments
