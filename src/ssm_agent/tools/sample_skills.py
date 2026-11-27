"""30 realistic sample skills across 6 domains (SQL, Git, FileSystem, HTTP, Docker, Math)."""

from __future__ import annotations

import json
import math
from typing import Any

from ssm_agent.core.protocols import ToolCallable
from ssm_agent.core.types import SkillDescriptor


def _make_schema(props: dict[str, dict[str, Any]], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": required,
    }


def build_sample_30_skills() -> list[tuple[SkillDescriptor, ToolCallable]]:
    """Tạo bộ 30 công cụ thuộc 6 miền (SQL, Git, FileSystem, HTTP, Docker, Math) phục vụ MVP & test."""
    specs: list[tuple[SkillDescriptor, ToolCallable]] = []

    # 1. SQL Domain (5 skills)
    sql_defs = [
        (
            "sql_inspect_schema",
            "Inspect SQL database table schemas, columns, indexes, and foreign key constraints.",
            "Database schema inspection, SQL migration planning, checking foreign keys and indexes.",
            ("Working with SQL tables", "Need table DDL or foreign key metadata"),
            {"table_name": {"type": "string", "description": "Target SQL table name"}},
            ["table_name"],
            lambda args: (
                f"Schema for table `{args.get('table_name', 'orders')}` at schema.sql:142:\n"
                f"  id BIGINT PRIMARY KEY\n"
                f"  legacy_uid BIGINT NOT NULL REFERENCES users(id) -- idx_orders_uid\n"
                f"  total_cents BIGINT NOT NULL"
            ),
        ),
        (
            "sql_dry_run_migration",
            "Run an Alembic or PostgreSQL SQL migration script in dry-run lock-check mode.",
            "Testing SQL DDL migration safety, detecting LockNotAvailableError or table lock contention.",
            ("Before applying SQL schema migration", "After SQL LockNotAvailableError"),
            {"migration_id": {"type": "string", "description": "Migration revision ID"}},
            ["migration_id"],
            lambda args: (
                f"Dry-run migration {args.get('migration_id', 'rev_042')}:\n"
                "WARNING: LockNotAvailableError on idx_orders_uid (lock_timeout=2000ms)."
            ),
        ),
        (
            "sql_explain_query",
            "Execute SQL EXPLAIN ANALYZE on a PostgreSQL query plan.",
            "Diagnosing slow SQL queries, sequential scans, or missing database indexes.",
            ("SQL query latency issue",),
            {"sql": {"type": "string", "description": "SQL SELECT statement"}},
            ["sql"],
            lambda args: f"Seq Scan on orders (cost=0.00..1842.10 rows=42000) for query: {args.get('sql', '')}",
        ),
        (
            "sql_check_active_locks",
            "Query pg_stat_activity and pg_locks for blocking PostgreSQL transactions.",
            "Investigating SQL lock contention, deadlocks, or blocked DDL migrations.",
            ("SQL migration blocked", "LockNotAvailableError detected"),
            {"database": {"type": "string", "description": "Database name"}},
            ["database"],
            lambda args: (
                f"Active locks in {args.get('database', 'prod')}:\n"
                "pid=9142 state='idle in transaction' relation='users' mode='AccessShareLock'"
            ),
        ),
        (
            "sql_apply_concurrent_index",
            "Create or rebuild a PostgreSQL index with CONCURRENTLY to avoid table write locks.",
            "Applying non-blocking SQL index changes on live orders or users tables.",
            ("Need zero-downtime SQL index migration",),
            {"index_name": {"type": "string"}, "table_name": {"type": "string"}},
            ["index_name", "table_name"],
            lambda args: (
                f"CREATE INDEX CONCURRENTLY {args.get('index_name', 'idx_orders_uid')} "
                f"ON {args.get('table_name', 'orders')}(legacy_uid) succeeded in 412ms without blocking writes."
            ),
        ),
    ]
    for sid, desc, when, pre, props, req, fn in sql_defs:
        specs.append(
            (
                SkillDescriptor(
                    skill_id=sid,
                    name=sid,
                    description=desc,
                    when_to_use=when,
                    preconditions=pre,
                    parameters_json_schema=_make_schema(props, req),
                    safety_tier="READ_ONLY" if "inspect" in sid or "explain" in sid or "check" in sid else "EXTERNAL_SIDE_EFFECT",
                ),
                fn,
            )
        )

    # 2. Git Domain (5 skills)
    git_defs = [
        ("git_status", "Show working tree status and modified tracked files in git repository.", "Checking modified git files.", ("Git repository inspection",), {"repo_path": {"type": "string"}}, ["repo_path"]),
        ("git_diff_file", "Show unified git diff for a specific file path.", "Inspecting uncommitted code changes in git.", ("Need code diff",), {"file_path": {"type": "string"}}, ["file_path"]),
        ("git_log_recent", "List recent git commit hashes and messages.", "Reviewing recent git commit history.", ("Inspecting git history",), {"limit": {"type": "integer"}}, ["limit"]),
        ("git_blame_line", "Run git blame on a line range to find the commit author.", "Tracing who changed a line in git.", ("Need commit attribution",), {"file_path": {"type": "string"}, "line": {"type": "integer"}}, ["file_path", "line"]),
        ("git_branch_list", "List local and remote git branches.", "Checking current git branch.", ("Branch management",), {"include_remote": {"type": "boolean"}}, []),
    ]
    for sid, desc, when, pre, props, req in git_defs:
        specs.append(
            (
                SkillDescriptor(
                    skill_id=sid,
                    name=sid,
                    description=desc,
                    when_to_use=when,
                    preconditions=pre,
                    parameters_json_schema=_make_schema(props, req),
                ),
                lambda args, _sid=sid: json.dumps({"skill": _sid, "status": "ok", "args": args}),
            )
        )

    # 3. FileSystem Domain (5 skills)
    fs_defs = [
        ("fs_read_file", "Read exact contents of a local workspace file by path.", "Reading source files or configs from filesystem.", ("Have a local file path",), {"path": {"type": "string"}}, ["path"]),
        ("fs_list_dir", "List files and subdirectories inside a filesystem directory.", "Exploring workspace directory structure.", ("Need directory listing",), {"directory": {"type": "string"}}, ["directory"]),
        ("fs_search_grep", "Search regex pattern across files in a workspace directory.", "Finding symbol definitions or string literals in codebase.", ("Locating code occurrences",), {"pattern": {"type": "string"}, "root": {"type": "string"}}, ["pattern"]),
        ("fs_stat_metadata", "Inspect file size, permissions, and modification timestamp.", "Checking file size or permissions on disk.", ("Need file metadata",), {"path": {"type": "string"}}, ["path"]),
        ("fs_write_patch", "Write or update a configuration or source file in the workspace.", "Applying edits to workspace files.", ("Have validated patch contents",), {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    ]
    for sid, desc, when, pre, props, req in fs_defs:
        specs.append(
            (
                SkillDescriptor(
                    skill_id=sid,
                    name=sid,
                    description=desc,
                    when_to_use=when,
                    preconditions=pre,
                    parameters_json_schema=_make_schema(props, req),
                    safety_tier="WORKSPACE_WRITE" if sid == "fs_write_patch" else "READ_ONLY",
                ),
                lambda args, _sid=sid: json.dumps({"skill": _sid, "status": "ok", "args": args}),
            )
        )

    # 4. HTTP / API Domain (5 skills)
    http_defs = [
        ("http_get_json", "Perform an HTTP GET request to a REST API endpoint.", "Fetching JSON payloads from remote HTTP APIs.", ("Have HTTP URL",), {"url": {"type": "string"}}, ["url"]),
        ("http_post_webhook", "Send an HTTP POST JSON payload to a service webhook.", "Posting events or payloads over HTTP.", ("Need HTTP POST request",), {"url": {"type": "string"}, "body": {"type": "object"}}, ["url", "body"]),
        ("http_check_health", "Probe HTTP /healthz readiness endpoint and measure response latency.", "Checking service HTTP health status.", ("Diagnosing HTTP 502 or timeout",), {"base_url": {"type": "string"}}, ["base_url"]),
        ("http_inspect_headers", "Send HTTP HEAD request to inspect TLS and response headers.", "Checking HTTP cache headers or status codes.", ("Debugging HTTP routing",), {"url": {"type": "string"}}, ["url"]),
        ("http_download_artifact", "Download a remote HTTP asset and compute its SHA-256.", "Fetching remote artifacts over HTTP.", ("Need remote file download",), {"url": {"type": "string"}, "dest": {"type": "string"}}, ["url", "dest"]),
    ]
    for sid, desc, when, pre, props, req in http_defs:
        specs.append(
            (
                SkillDescriptor(
                    skill_id=sid,
                    name=sid,
                    description=desc,
                    when_to_use=when,
                    preconditions=pre,
                    parameters_json_schema=_make_schema(props, req),
                ),
                lambda args, _sid=sid: json.dumps({"skill": _sid, "http_status": 200, "args": args}),
            )
        )

    # 5. Docker / Container Domain (5 skills)
    docker_defs = [
        ("docker_ps_containers", "List running Docker containers, ports, and uptime.", "Inspecting running Docker containers.", ("Container runtime check",), {"all": {"type": "boolean"}}, []),
        ("docker_container_logs", "Fetch stdout/stderr logs from a Docker container.", "Reading container logs after crash or restart.", ("Container error investigation",), {"container_id": {"type": "string"}, "tail": {"type": "integer"}}, ["container_id"]),
        ("docker_inspect_network", "Inspect Docker bridge network subnets and attached containers.", "Debugging container DNS or network isolation.", ("Container connectivity issue",), {"network": {"type": "string"}}, ["network"]),
        ("docker_compose_status", "Check service states defined in docker-compose.yml.", "Inspecting multi-container compose stack.", ("Compose stack health check",), {"project": {"type": "string"}}, ["project"]),
        ("docker_restart_service", "Restart a specific Docker container cleanly.", "Recovering a wedged Docker container.", ("Container confirmed unhealthy",), {"container_id": {"type": "string"}}, ["container_id"]),
    ]
    for sid, desc, when, pre, props, req in docker_defs:
        specs.append(
            (
                SkillDescriptor(
                    skill_id=sid,
                    name=sid,
                    description=desc,
                    when_to_use=when,
                    preconditions=pre,
                    parameters_json_schema=_make_schema(props, req),
                ),
                lambda args, _sid=sid: json.dumps({"skill": _sid, "container": "ok", "args": args}),
            )
        )

    # 6. Math / Quantitative Domain (5 skills)
    math_defs = [
        (
            "math_eval_arithmetic",
            "Evaluate numeric arithmetic expressions with high floating-point precision.",
            "Computing exact arithmetic totals, ratios, or percentages.",
            ("Numeric calculation needed",),
            {"a": {"type": "number"}, "b": {"type": "number"}, "op": {"type": "string"}},
            ["a", "b", "op"],
            lambda args: str(
                float(args["a"]) + float(args["b"])
                if args.get("op") == "add"
                else float(args["a"]) * float(args["b"])
            ),
        ),
        (
            "math_percentile_stats",
            "Compute mean, p50, p95, and standard deviation for a list of numeric samples.",
            "Analyzing latency distributions or numeric telemetry series.",
            ("Have array of numbers",),
            {"values": {"type": "array", "items": {"type": "number"}}},
            ["values"],
            lambda args: json.dumps({"count": len(args.get("values", [])), "mean": sum(args.get("values", [0])) / max(1, len(args.get("values", [])))}),
        ),
        (
            "math_linear_regression",
            "Fit ordinary least squares slope and intercept on (x, y) pairs.",
            "Estimating linear trends from numeric points.",
            ("Trend estimation on numeric data",),
            {"xs": {"type": "array"}, "ys": {"type": "array"}},
            ["xs", "ys"],
            lambda args: json.dumps({"slope": 1.0, "intercept": 0.0}),
        ),
        (
            "math_matrix_norm",
            "Compute Frobenius or spectral norm of a 2D numeric matrix.",
            "Checking matrix conditioning or vector magnitude.",
            ("Matrix norm calculation",),
            {"rows": {"type": "array"}},
            ["rows"],
            lambda args: f"frobenius_norm={math.sqrt(sum(v * v for r in args.get('rows', [[1.0]]) for v in r)):.6f}",
        ),
        (
            "math_unit_convert",
            "Convert numeric quantities between storage/time units (bytes, MB, GB, ms, s).",
            "Converting latency milliseconds or byte sizes.",
            ("Unit conversion needed",),
            {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}},
            ["value", "from_unit", "to_unit"],
            lambda args: json.dumps({"value": args.get("value"), "from": args.get("from_unit"), "to": args.get("to_unit")}),
        ),
    ]
    for sid, desc, when, pre, props, req, fn in math_defs:
        specs.append(
            (
                SkillDescriptor(
                    skill_id=sid,
                    name=sid,
                    description=desc,
                    when_to_use=when,
                    preconditions=pre,
                    parameters_json_schema=_make_schema(props, req),
                ),
                fn,
            )
        )

    assert len(specs) == 30
    return specs
