"""Deterministic symbolic anchor extractor (no LLM calls)."""

from __future__ import annotations

import re

from ssm_agent.core.types import AnchorMetadata

_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\(?:[^\s\"'<>|*?]+)")
_POSIX_PATH_RE = re.compile(r"(?<![:\w])/(?:[\w.\-]+/)+[\w.\-]+(?::\d+)?")
_FILE_EXT_RE = re.compile(
    r"\b[\w\-]+\.(?:py|sql|toml|yaml|yml|json|conf|cfg|ini|sh|log|md|env|ts|js|txt|csv)\b(?::\d+)?"
)
_ERROR_CODE_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9]*(?:Error|Exception|Failure|Timeout)|"
    r"ECONNREFUSED|ETIMEDOUT|ENOENT|EACCES|EPERM|EADDRINUSE|EPIPE|SIGKILL|SIGTERM|"
    r"HTTP\s*[45]\d{2})\b"
)
_IDENT_RE = re.compile(
    r"\b(?:[A-Z][A-Z0-9_]{2,}|[a-z]+_[a-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*)\b"
)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z_])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+(?:[eE][+-]?\d+)?|\d{2,}(?:[eE][+-]?\d+)?)(?![A-Za-z_])"
)


def _dedup_capped(matches: list[str], cap: int) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in matches:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
            if len(out) >= cap:
                break
    return tuple(out)


def extract_anchors(text: str, max_per_kind: int = 64) -> AnchorMetadata:
    """Trích xuất tất định các Symbolic Anchors (URLs, file paths, errors, identifiers, numbers)."""
    if not text:
        return AnchorMetadata()

    urls = _dedup_capped(_URL_RE.findall(text), max_per_kind)
    raw_paths = (
        _WIN_PATH_RE.findall(text)
        + _POSIX_PATH_RE.findall(text)
        + _FILE_EXT_RE.findall(text)
    )
    file_paths = _dedup_capped(raw_paths, max_per_kind)
    error_codes = _dedup_capped(_ERROR_CODE_RE.findall(text), max_per_kind)
    identifiers = _dedup_capped(_IDENT_RE.findall(text), max_per_kind)
    numbers = _dedup_capped(_NUMBER_RE.findall(text), max_per_kind)

    return AnchorMetadata(
        file_paths=file_paths,
        identifiers=identifiers,
        numbers=numbers,
        error_codes=error_codes,
        urls=urls,
    )
