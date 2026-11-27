"""Production workspace tools with strict path containment inside workspace_root."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from ssm_agent.core.exceptions import WorkspacePathError
from ssm_agent.core.protocols import ToolCallable
from ssm_agent.core.types import SkillDescriptor

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".hypothesis",
        ".oil_workspace",
        "node_modules",
    }
)


def resolve_safe_workspace_path(workspace_root: Path, user_path: str) -> Path:
    """
    Giải quyết đường dẫn và cưỡng chế nghiêm ngặt nằm bên trong `workspace_root`.
    Chặn triệt để `../`, symlink trỏ ra ngoài, null byte, và đường dẫn tuyệt đối ngoài sandbox.
    """
    if not isinstance(user_path, str):
        raise WorkspacePathError(f"Path must be a string, got {type(user_path).__name__}")
    if "\x00" in user_path:
        raise WorkspacePathError("Null byte is not allowed in workspace path.")

    cleaned = user_path.strip() or "."
    root_resolved = Path(workspace_root).resolve(strict=True)

    candidate_raw = Path(cleaned)
    # On Windows, paths starting with '/' or '\' without drive letter are rooted at current drive
    if candidate_raw.is_absolute() or cleaned.startswith(("/", "\\")):
        candidate = candidate_raw
    else:
        candidate = root_resolved / candidate_raw

    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(root_resolved):
        raise WorkspacePathError(
            f"Path containment violation: '{user_path}' resolves to '{resolved}' "
            f"outside workspace '{root_resolved}'."
        )
    return resolved


def _is_binary_file(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            chunk = f.read(1024)
        return b"\x00" in chunk
    except OSError:
        return True


def build_real_workspace_skills(
    workspace_root: Path,
) -> list[tuple[SkillDescriptor, ToolCallable]]:
    """
    Xây dựng bộ 6 công cụ thật thao tác trên mã nguồn trong `workspace_root`:
    - fs_list_dir
    - fs_read_file
    - fs_write_patch
    - fs_search_grep
    - git_status_diff
    - run_pytest_target
    """
    root_resolved = Path(workspace_root).resolve(strict=True)

    def _fs_list_dir(args: dict[str, Any]) -> str:
        rel_arg = str(args.get("path", "."))
        target_dir = resolve_safe_workspace_path(root_resolved, rel_arg)
        if not target_dir.exists():
            return f"ERROR: Directory not found: {rel_arg}"
        if not target_dir.is_dir():
            return f"ERROR: Path is not a directory: {rel_arg}"

        entries: list[str] = []
        for entry in sorted(target_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if entry.name in _IGNORED_DIRS:
                continue
            resolved_entry = entry.resolve(strict=False)
            if not resolved_entry.is_relative_to(root_resolved):
                continue
            rel_posix = resolved_entry.relative_to(root_resolved).as_posix()
            if entry.is_dir():
                entries.append(f"[DIR]  {rel_posix}/")
            else:
                size_bytes = entry.stat().st_size
                entries.append(f"[FILE] {rel_posix} ({size_bytes} bytes)")

        if not entries:
            return f"Directory '{rel_arg}' is empty."
        return "\n".join(entries)

    def _fs_read_file(args: dict[str, Any]) -> str:
        rel_arg = str(args["path"])
        start_line = max(1, int(args.get("start_line", 1)))
        end_line = max(start_line, int(args.get("end_line", 200)))
        target_file = resolve_safe_workspace_path(root_resolved, rel_arg)

        if not target_file.exists():
            return f"ERROR: File not found: {rel_arg}"
        if not target_file.is_file():
            return f"ERROR: Path is not a regular file: {rel_arg}"

        text = target_file.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return f"File: {target_file.relative_to(root_resolved).as_posix()} (empty, 0 lines)"

        s_idx = min(start_line, total_lines)
        e_idx = min(end_line, total_lines)
        numbered = [f"{ln:4d} | {lines[ln - 1]}" for ln in range(s_idx, e_idx + 1)]
        rel_posix = target_file.relative_to(root_resolved).as_posix()
        header = f"File: {rel_posix} (lines {s_idx}-{e_idx} of {total_lines})"
        return header + "\n" + "\n".join(numbered)

    def _fs_write_patch(args: dict[str, Any]) -> str:
        rel_arg = str(args["path"])
        old_text = str(args["old_text"])
        new_text = str(args["new_text"])
        target_file = resolve_safe_workspace_path(root_resolved, rel_arg)

        if not old_text:
            return "ERROR: old_text must be non-empty."
        if not target_file.exists():
            return f"ERROR: File not found: {rel_arg}"
        if not target_file.is_file():
            return f"ERROR: Path is not a regular file: {rel_arg}"

        rel_posix = target_file.relative_to(root_resolved).as_posix()
        with open(target_file, "r", encoding="utf-8", newline="") as f:
            content = f.read()

        actual_old = old_text
        actual_new = new_text
        matches = content.count(actual_old)
        if matches == 0 and "\r\n" in content and "\r\n" not in old_text:
            crlf_old = old_text.replace("\n", "\r\n")
            if content.count(crlf_old) > 0:
                actual_old = crlf_old
                actual_new = new_text.replace("\n", "\r\n")
                matches = content.count(actual_old)

        if matches == 0:
            return (
                f"ERROR: old_text not found in '{rel_posix}' (0 matches). "
                "Read the file first to verify exact text."
            )
        if matches > 1:
            return (
                f"ERROR: old_text matched {matches} locations in '{rel_posix}'. "
                "Provide more surrounding context so it matches uniquely."
            )

        updated = content.replace(actual_old, actual_new, 1)
        with open(target_file, "w", encoding="utf-8", newline="") as f:
            f.write(updated)

        return f"SUCCESS: Patched '{rel_posix}' (1 replacement applied)."

    def _fs_search_grep(args: dict[str, Any]) -> str:
        pattern = str(args["pattern"])
        rel_arg = str(args.get("path", "."))
        target = resolve_safe_workspace_path(root_resolved, rel_arg)

        if not target.exists():
            return f"ERROR: Search path not found: {rel_arg}"

        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return f"ERROR: Invalid regex pattern '{pattern}': {exc}"

        files_to_scan: list[Path] = []
        if target.is_file():
            files_to_scan.append(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
                dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
                for fname in sorted(filenames):
                    fpath = Path(dirpath) / fname
                    resolved_f = fpath.resolve(strict=False)
                    if resolved_f.is_relative_to(root_resolved) and resolved_f.is_file():
                        files_to_scan.append(resolved_f)

        hits: list[str] = []
        for fpath in files_to_scan:
            if _is_binary_file(fpath):
                continue
            rel_posix = fpath.relative_to(root_resolved).as_posix()
            try:
                with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                    for line_no, line in enumerate(f, start=1):
                        if regex.search(line):
                            hits.append(f"{rel_posix}:{line_no}: {line.rstrip()}")
                            if len(hits) >= 200:
                                return "\n".join(hits) + "\n... [truncated at 200 matches]"
            except OSError:
                continue

        return "\n".join(hits) if hits else "No matches found."

    def _git_status_diff(args: dict[str, Any]) -> str:
        include_diff = bool(args.get("include_diff", False))
        try:
            status_proc = subprocess.run(
                ["git", "status", "--short"],
                cwd=str(root_resolved),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
        except subprocess.TimeoutExpired:
            return "ERROR: git status timed out after 10s."
        except FileNotFoundError:
            return "ERROR: git executable not found on PATH."

        if status_proc.returncode != 0:
            err = (status_proc.stderr or status_proc.stdout).strip()
            return f"ERROR: git status failed (exit={status_proc.returncode}): {err}"

        status_out = status_proc.stdout.strip() or "(clean working tree)"
        sections = [f"GIT_STATUS:\n{status_out}"]

        if include_diff:
            try:
                diff_proc = subprocess.run(
                    ["git", "diff"],
                    cwd=str(root_resolved),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10,
                )
                diff_out = diff_proc.stdout.strip() or "(no unstaged diff)"
                sections.append(f"GIT_DIFF:\n{diff_out}")
            except subprocess.TimeoutExpired:
                sections.append("GIT_DIFF:\nERROR: git diff timed out after 10s.")

        return "\n\n".join(sections)

    def _run_pytest_target(args: dict[str, Any]) -> str:
        target = str(args.get("target", ".")).strip() or "."
        if target.startswith("-"):
            raise WorkspacePathError("CLI flags are not allowed in pytest target.")

        file_part, *node_parts = target.split("::")
        resolved_target = resolve_safe_workspace_path(root_resolved, file_part or ".")
        if resolved_target == root_resolved:
            rel_target = "."
        else:
            rel_target = resolved_target.relative_to(root_resolved).as_posix()

        safe_target = rel_target if not node_parts else f"{rel_target}::{'::'.join(node_parts)}"

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", safe_target, "--tb=short"],
                cwd=str(root_resolved),
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            combined = "\n".join(
                part for part in (proc.stdout.rstrip(), proc.stderr.rstrip()) if part
            )
            return f"EXIT_CODE={proc.returncode}\n{combined}".strip()
        except subprocess.TimeoutExpired as exc:
            return f"ERROR: pytest timed out after 30s on target '{safe_target}': {exc}"

    skills: list[tuple[SkillDescriptor, ToolCallable]] = [
        (
            SkillDescriptor(
                skill_id="fs_list_dir",
                name="fs_list_dir",
                description="List files and subdirectories inside the sandboxed workspace directory.",
                when_to_use="Exploring project structure or finding source and test files.",
                preconditions=("Need directory listing inside workspace",),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "default": ".", "description": "Relative path inside workspace"},
                    },
                    "required": [],
                },
                safety_tier="READ_ONLY",
            ),
            _fs_list_dir,
        ),
        (
            SkillDescriptor(
                skill_id="fs_read_file",
                name="fs_read_file",
                description="Read UTF-8 file contents with line numbers inside the sandboxed workspace.",
                when_to_use="Inspecting source code or test files before patching bugs.",
                preconditions=("Have a file path inside workspace",),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path relative to workspace"},
                        "start_line": {"type": "integer", "default": 1},
                        "end_line": {"type": "integer", "default": 200},
                    },
                    "required": ["path"],
                },
                safety_tier="READ_ONLY",
            ),
            _fs_read_file,
        ),
        (
            SkillDescriptor(
                skill_id="fs_write_patch",
                name="fs_write_patch",
                description="Patch a workspace file by replacing a unique exact old_text block with new_text.",
                when_to_use="Fixing bugs or editing source code after reading exact lines.",
                preconditions=("Read file first to know exact old_text",),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path relative to workspace"},
                        "old_text": {"type": "string", "description": "Unique exact text to replace"},
                        "new_text": {"type": "string", "description": "Replacement text"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
                safety_tier="WORKSPACE_WRITE",
            ),
            _fs_write_patch,
        ),
        (
            SkillDescriptor(
                skill_id="fs_search_grep",
                name="fs_search_grep",
                description="Search regex pattern across text files in the sandboxed workspace.",
                when_to_use="Finding function definitions, usages, or error strings in code.",
                preconditions=("Searching symbol or pattern in workspace",),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Regex pattern to search"},
                        "path": {"type": "string", "default": ".", "description": "Subdirectory or file"},
                    },
                    "required": ["pattern"],
                },
                safety_tier="READ_ONLY",
            ),
            _fs_search_grep,
        ),
        (
            SkillDescriptor(
                skill_id="git_status_diff",
                name="git_status_diff",
                description="Run git status --short (and optional git diff) inside the sandboxed workspace.",
                when_to_use="Reviewing modified files and code diffs after patching.",
                preconditions=("Checking git working tree changes",),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "include_diff": {"type": "boolean", "default": False},
                    },
                    "required": [],
                },
                safety_tier="READ_ONLY",
            ),
            _git_status_diff,
        ),
        (
            SkillDescriptor(
                skill_id="run_pytest_target",
                name="run_pytest_target",
                description="Execute pytest on a target test file or directory inside the sandboxed workspace.",
                when_to_use="Running tests to diagnose failures or verify bug fixes.",
                preconditions=("Verify tests or diagnose failing tests",),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "default": ".", "description": "Test file or dir inside workspace"},
                    },
                    "required": [],
                },
                safety_tier="READ_ONLY",
            ),
            _run_pytest_target,
        ),
    ]
    return skills
