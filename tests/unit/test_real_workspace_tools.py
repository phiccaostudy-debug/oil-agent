"""Unit tests for Phase 6 Real Workspace Tools (TC-6.1 .. TC-6.3)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from ssm_agent.bridge.embedder import DeterministicHashEmbedder
from ssm_agent.core.exceptions import WorkspacePathError
from ssm_agent.memory import RawMemoryStore
from ssm_agent.memory.raw_store import estimate_token_count
from ssm_agent.routing import SkillRouter
from ssm_agent.ssm import PurePyTorchSelectiveSSM, SSMContextEngine, UnifiedStateIndex
from ssm_agent.tools import build_real_workspace_skills, register_builtin_memory_skills


def _tool_map(workspace_root: Path):
    return {desc.skill_id: fn for desc, fn in build_real_workspace_skills(workspace_root)}


def test_tc_6_1_path_traversal_security(tmp_path: Path) -> None:
    """TC-6.1: Path containment blocks ../, outside drive/absolute paths, flag injection, and escaping symlinks."""
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("SECRET_KEY=top_secret", encoding="utf-8")

    tools = _tool_map(sandbox)

    bad_paths = [
        "../outside_secret.txt",
        "../../outside_secret.txt",
        "sub/../../outside_secret.txt",
        str(outside_file),
        r"C:\Windows\win.ini",
        r"\Windows\System32",
        "/etc/passwd",
        "bad\x00path.txt",
    ]
    for bad in bad_paths:
        with pytest.raises(WorkspacePathError):
            tools["fs_read_file"]({"path": bad})
        with pytest.raises(WorkspacePathError):
            tools["fs_write_patch"]({"path": bad, "old_text": "a", "new_text": "b"})
        with pytest.raises(WorkspacePathError):
            tools["fs_list_dir"]({"path": bad})
        with pytest.raises(WorkspacePathError):
            tools["fs_search_grep"]({"pattern": "SECRET", "path": bad})
        with pytest.raises(WorkspacePathError):
            tools["run_pytest_target"]({"target": bad})

    with pytest.raises(WorkspacePathError):
        tools["run_pytest_target"]({"target": "-o addopts=--version"})

    # Test symlink escape if OS permits symlink creation
    escape_link = sandbox / "escape_link.txt"
    try:
        os.symlink(outside_file, escape_link)
    except OSError:
        escape_link = None

    if escape_link is not None:
        with pytest.raises(WorkspacePathError):
            tools["fs_read_file"]({"path": "escape_link.txt"})


def test_tc_6_2_real_file_ops_and_git_status(tmp_path: Path) -> None:
    """TC-6.2: Real list, read, grep, patch (error on 0 or >1 match), and git status/diff."""
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / ".git_dummy").mkdir()
    (ws / "__pycache__").mkdir()
    (ws / ".venv").mkdir()
    (ws / "src").mkdir()

    target_py = ws / "src" / "app.py"
    target_py.write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a - b  # BUG\n\n"
        "def tag() -> str:\n"
        "    return 'dup'\n"
        "    # dup\n",
        encoding="utf-8",
    )

    # Init git repo so git_status_diff runs cleanly
    subprocess.run(["git", "init"], cwd=str(ws), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(ws), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(ws), check=True, capture_output=True)
    subprocess.run(["git", "add", "src/app.py"], cwd=str(ws), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(ws), check=True, capture_output=True)

    tools = _tool_map(ws)

    listing = tools["fs_list_dir"]({"path": "."})
    assert "[DIR]  src/" in listing
    assert "__pycache__" not in listing
    assert ".venv" not in listing
    assert ".git/" not in listing

    read_out = tools["fs_read_file"]({"path": "src/app.py", "start_line": 1, "end_line": 3})
    assert "   2 |     return a - b  # BUG" in read_out

    grep_out = tools["fs_search_grep"]({"pattern": r"return a - b", "path": "."})
    assert "src/app.py:2:     return a - b  # BUG" in grep_out

    # 0-match error
    err_zero = tools["fs_write_patch"](
        {"path": "src/app.py", "old_text": "nonexistent_line", "new_text": "x"}
    )
    assert err_zero.startswith("ERROR:")

    # Multi-match error
    err_multi = tools["fs_write_patch"](
        {"path": "src/app.py", "old_text": "dup", "new_text": "unique"}
    )
    assert err_multi.startswith("ERROR:") and "2 locations" in err_multi

    # Unique patch succeeds
    ok_patch = tools["fs_write_patch"](
        {"path": "src/app.py", "old_text": "return a - b  # BUG", "new_text": "return a + b"}
    )
    assert ok_patch.startswith("SUCCESS:")
    assert "return a + b" in target_py.read_text(encoding="utf-8")

    git_out = tools["git_status_diff"]({"include_diff": True})
    assert "M src/app.py" in git_out
    assert "+    return a + b" in git_out


def test_tc_6_3_real_pytest_and_distillation(tmp_path: Path) -> None:
    """TC-6.3: Real failing pytest output goes through RawMemoryStore & distills <= 350 tokens keeping exact error."""
    ws = tmp_path / "calc_proj"
    ws.mkdir()

    (ws / "buggy_calc.py").write_text(
        "def apply_discount(price: float, pct: float) -> float:\n"
        "    return round(price * (1.0 + pct / 100.0), 2)\n",
        encoding="utf-8",
    )
    (ws / "test_buggy_calc.py").write_text(
        "from buggy_calc import apply_discount\n\n"
        "def test_discount_verbose() -> None:\n"
        "    for i in range(180):\n"
        "        print(f'TRACE iteration={i:03d} sample_val={i * 1.25:.2f} ok=True')\n"
        "    got = apply_discount(100.0, 15.0)\n"
        "    assert got == 85.0, f'expected 85.0, got {got}'\n",
        encoding="utf-8",
    )

    store_dir = tmp_path / "smca_store"
    store = RawMemoryStore(store_dir)
    try:
        idx = UnifiedStateIndex(d_route=256)
        bb = PurePyTorchSelectiveSSM(d_model=256, d_state=64, num_layers=2)
        emb = DeterministicHashEmbedder(embedding_dim=384)
        engine = SSMContextEngine(raw_store=store, unified_index=idx, backbone=bb, embedder=emb, d_route=256)
        router = SkillRouter(ssm_engine=engine, raw_store=store, unified_index=idx, embedder=emb)
        register_builtin_memory_skills(router, engine, store)
        for desc, fn in build_real_workspace_skills(ws):
            router.register_skill(desc, fn)

        distilled = router.execute_and_distill(
            skill_id="run_pytest_target",
            arguments={"target": "test_buggy_calc.py"},
            step_id="step_test",
            step_goal="Run pytest to find AssertionError in test_buggy_calc.py",
            unlocked_skill_ids={"run_pytest_target", "memory_retrieve"},
            distill_token_budget=350,
        )

        assert distilled.distilled_token_count <= 350
        assert estimate_token_count(distilled.distilled_text) <= 350
        assert "AssertionError" in distilled.distilled_text
        assert "test_buggy_calc.py" in distilled.distilled_text

        full_raw = store.dereference(distilled.root_pointer, verify_checksum=True)
        assert "EXIT_CODE=1" in full_raw
        assert "TRACE iteration=179" in full_raw
        assert "expected 85.0, got 115.0" in full_raw
    finally:
        store.close()
