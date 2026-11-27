# RFC SPECIFICATION: Persistent Project Workspace (Micro-Step Execution) & Dynamic Skill OS

> **Document Status:** RFC Blueprint v0.2 (Design-Only — Ready for Post-MVP Integration)  
> **Target Branch:** `rfc/new-features`  
> **Compatibility Baseline:** [`ARCHITECTURE.md`](ARCHITECTURE.md) (`RawMemoryStore`, `UnifiedStateIndex`, `SSMContextEngine`, `SkillRouter`, `AgentOrchestrator`)  
> **Scope:** Thiết kế kiến trúc, cấu trúc lưu trữ bền vững, luồng dữ liệu, Data Contracts & Interface Signatures, phân tích rủi ro kỹ thuật và lộ trình tích hợp cho hai tính năng nâng cấp lớn (**Tính năng A: Persistent Project Workspace & Micro-Step Execution** và **Tính năng B: Dynamic Skill OS**). Tài liệu này **không thay đổi bất kỳ mã nguồn hiện hành nào** trong `src/` hoặc `tests/`.

---

## Mục lục

1. [Tổng quan Tiến hóa Kiến trúc (v0.1 MVP → v0.2 Cognitive OS)](#1-tổng-quan-tiến-hóa-kiến-trúc-v01-mvp--v02-cognitive-os)
2. [Sơ đồ Luồng Hoạt động (Mermaid Diagrams)](#2-sơ-đồ-luồng-hoạt-động-mermaid-diagrams)
   - [2.1. Tính năng A — Chu trình Sống Micro-Step ("Resume → 1 Micro-Step → Verify → Snapshot → Freeze")](#21-tính-năng-a--chu-trình-sống-micro-step-resume--1-micro-step--verify--snapshot--freeze)
   - [2.2. Tính năng A — Giao thức Time-Travel / Rollback Đồng bộ 4 Tầng](#22-tính-năng-a--giao-thức-time-travel--rollback-đồng-bộ-4-tầng)
   - [2.3. Tính năng B — Luồng "Add Skill" Một lần Biên dịch & Hot-Reload](#23-tính-năng-b--luồng-add-skill-một-lần-biên-dịch--hot-reload)
   - [2.4. Tính năng B — Cơ chế Thực thi Cô lập 4 Lớp (Security Gate & Sandbox)](#24-tính-năng-b--cơ-chế-thực-thi-cô-lập-4-lớp-security-gate--sandbox)
3. [Cấu trúc Thư mục `.oil_workspace/` và Định dạng Lưu trữ](#3-cấu-trúc-thư-mục-oil_workspace-và-định-dạng-lưu-trữ)
   - [3.1. Cây Thư mục Chuẩn của `.oil_workspace/`](#31-cây-thư-mục-chuẩn-của-oil_workspace)
   - [3.2. Đặc tả Schema Lưu trữ & Chứng minh Ngân sách Token Đi ngang](#32-đặc-tả-schema-lưu-trữ--chứng-minh-ngân-sách-token-đi-ngang)
4. [Data Contracts & Interface Signatures](#4-data-contracts--interface-signatures)
   - [4.1. Điểm Móc Tương thích Tối thiểu trên Module Hiện tại](#41-điểm-móc-tương-thích-tối-thiểu-trên-module-hiện-tại)
   - [4.2. Workspace & Micro-Step Data Contracts (`workspace/types.py`)](#42-workspace--micro-step-data-contracts-workspacetypespy)
   - [4.3. `ProjectWorkspace` Interface (`workspace/project_workspace.py`)](#43-projectworkspace-interface-workspaceproject_workspacepy)
   - [4.4. `MicroStepRunner` Interface (`workspace/micro_runner.py`)](#44-microsteprunner-interface-workspacemicro_runnerpy)
   - [4.5. Dynamic Skill OS Contracts, `SkillCompiler` & `SandboxedSkillRunner` (`skills_os/`)](#45-dynamic-skill-os-contracts-skillcompiler--sandboxedskillrunner-skills_os)
5. [Phân tích Rủi ro Kỹ thuật & Cơ chế Phòng tránh](#5-phân-tích-rủi-ro-kỹ-thuật--cơ-chế-phòng-tránh)
6. [Lộ trình Tích hợp (Integration Roadmap)](#6-lộ-trình-tích-hợp-integration-roadmap)

---

## 1. Tổng quan Tiến hóa Kiến trúc (v0.1 MVP → v0.2 Cognitive OS)

Phiên bản v0.1 của **SSM-Mediated Cognitive Agent (SMCA)** đã giải quyết thành công nút thắt nén ngữ cảnh $O(1)$ thông qua `SSMContextEngine`, giải tham chiếu không mất mát `RawMemoryStore`, và định tuyến công cụ qua `UnifiedStateIndex` + `SkillRouter`. Tuy nhiên, trong thực tế vận hành dự án phần mềm dài ngày:

1. **Vòng đời Phiên LLM Hiện tại Còn Dài & Dễ Trôi Ngữ cảnh:** Một `AgentOrchestrator.run_turn()` kéo dài qua nhiều bước tool liên tiếp dễ tích lũy nhiễu trong scratchpad cục bộ của `ExecutorAgent` và không có điểm dừng nguyên tử theo từng thay đổi trên đĩa.
2. **Chưa Có Time-Travel Đồng bộ Code ↔ Trí nhớ SSM:** Nếu một bước chỉnh sửa mã nguồn gây lỗi ở bước thứ 47, việc chỉ `git reset` mã nguồn sẽ khiến trạng thái ẩn $h_t$ của SSM và `RawMemoryStore` **vẫn giữ lại ký ức rác** về nhánh thất bại ("memory poisoning"); ngược lại, nếu xóa sạch trí nhớ mà không ghi chú rút kinh nghiệm, Agent dễ lặp lại đúng sai lầm cũ ("amnesia loop").
3. **Danh mục Công cụ Cố định Lúc Khởi tạo:** Các kỹ năng hiện đang đăng ký tĩnh qua code Python (`register_skill`). Hệ thống chưa có cơ chế tiếp nhận kỹ năng mới từ bên ngoài (file Python, Git repo, OpenAPI spec) theo mô hình **Compile-Once, Route-in-$O(1)$, Execute-in-Sandbox**.

Bản thiết kế v0.2 bổ sung hai phân hệ hoàn toàn tương thích ngược với v0.1:
- **Tính năng A — Persistent Project Workspace & Micro-Step Execution:** Biến mỗi phiên làm việc thành một **tick nguyên tử siêu ngắn** (*Cold Resume → 1 Micro-Step → Deterministic Check → Atomic Snapshot hoặc Synchronized Rollback → Freeze & Destroy LLM Session*).
- **Tính năng B — Dynamic Skill OS:** Biến tầng `SkillRouter` + `UnifiedStateIndex` thành một **hệ điều hành kỹ năng động**, nạp skill ngoài chỉ với **1 lần gọi LLM lúc biên dịch**, kiểm duyệt qua 4 lớp bảo mật, và hot-reload trực tiếp vào không gian trạng thái thống nhất.

---

## 2. Sơ đồ Luồng Hoạt động (Mermaid Diagrams)

### 2.1. Tính năng A — Chu trình Sống Micro-Step ("Resume → 1 Micro-Step → Verify → Snapshot → Freeze")

```mermaid
flowchart TB
    Trigger(["CLI / Scheduler / Webhook Trigger"]) --> AcquireLock["ProjectWorkspace.acquire_lock()"]
    AcquireLock --> ColdResume["Cold Resume từ .oil_workspace/\nLoad active_ssm.safetensors + active_unified.safetensors + task_board.json"]

    ColdResume --> CheckQueue{"Còn MicroTask PENDING\nhoặc FAILED_RETRYABLE?"}
    CheckQueue -- "Không" --> Decompose["PlannerAgent (1 call)\nTách Milestone kế tiếp thành 2-5 MicroTasks"]
    Decompose --> SaveBoard1["Lưu task_board.json"]
    SaveBoard1 --> ClaimTask
    CheckQueue -- "Có" --> ClaimTask["Chọn 1 MicroTask nguyên tử tiếp theo\n(trạng thái IN_PROGRESS)"]

    ClaimTask --> ScopedBrief["SSMContextEngine.build_planner_context()\n+ Scoped MicroTask Card + Failure Hints"]
    ScopedBrief --> UnlockSkills["SkillRouter.select_top_k_skills(top_k=4 + pinned)"]
    UnlockSkills --> EphemeralExec["Ephemeral ExecutorAgent (1 Micro-Step)\nNgân sách cố định ~800-1,200 tokens"]
    EphemeralExec --> VerifyGate["VerificationGate\n(Pytest / AST / File / Shell Check tất định)"]

    VerifyGate -- "PASS" --> MarkDone["Cập nhật MicroTask = DONE"]
    MarkDone --> TwoPhaseSnap["Atomic Snapshot (Git Tree + RawMemory Watermark\n+ ssm_state.safetensors + unified_index.safetensors)"]
    TwoPhaseSnap --> FreezeSession["Freeze & Destroy LLM Session\n(Release lock, đóng SQLite & file handles)"]

    VerifyGate -- "FAIL" --> CheckRetry{"attempt_count < max_attempts?"}
    CheckRetry -- "Có" --> RollbackSync["Time-Travel Rollback đồng bộ 4 tầng\n(Code + RawMemory + SSM h_t + UnifiedIndex)"]
    RollbackSync --> AttachHint["Gắn failure_hint (<120 ký tự) ngoài luồng SSM\nvào MicroTask trong task_board.json"]
    AttachHint --> FreezeSession

    CheckRetry -- "Không" --> RollbackDecomp["Rollback đồng bộ về Snapshot trước"]
    RollbackDecomp --> MarkDecomp["Đánh dấu MicroTask = NEEDS_DECOMPOSITION"]
    MarkDecomp --> FreezeSession
```

### 2.2. Tính năng A — Giao thức Time-Travel / Rollback Đồng bộ 4 Tầng

```mermaid
sequenceDiagram
    autonumber
    actor Runner as MicroStepRunner
    participant WS as ProjectWorkspace
    participant Git as Git Repo (refs/oil/snapshots)
    participant Mem as RawMemoryStore (JSONL + FTS5)
    participant SSM as SSMContextEngine (h_t + Sketch)
    participant Idx as UnifiedStateIndex (S^{d-1})

    Note over Runner,Idx: Bước k thất bại VerificationGate — cần quay ngược hoàn toàn về Snapshot S_{k-1}
    Runner->>WS: rollback_to_snapshot(snap_id="snap_k_minus_1", reason, hint)
    WS->>WS: Đọc & kiểm tra SHA-256 của SnapshotManifest(S_{k-1})

    rect rgb(245, 240, 230)
        Note over WS,Mem: Pha 1: Lưu trữ pháp y & cắt ngắn RawMemoryStore về đúng watermark
        WS->>Mem: truncate_to_watermark(eof_offset, max_seq, archive_path="graveyard/...")
        Mem->>Mem: Chép phần byte [eof_offset .. EOF] ra graveyard/ (nếu có)
        Mem->>Mem: Mở raw_memory.jsonl chế độ "r+b" -> os.truncate(eof_offset)
        Mem->>Mem: DELETE FROM memory_anchors_fts & memory_records WHERE sequence_num > max_seq
        Mem-->>WS: Đã khôi phục đúng watermark (byte_eof, max_seq)
    end

    rect rgb(235, 245, 255)
        Note over WS,Idx: Pha 2: Khôi phục đồng thời trạng thái SSM & UnifiedStateIndex
        WS->>SSM: load_checkpoint("snapshots/snap_k_minus_1/ssm_state.safetensors")
        SSM-->>WS: layer_states h_{k-1}, ActiveSketch, prev_x_ema khớp bit-exact
        WS->>Idx: UnifiedStateIndex.load("snapshots/snap_k_minus_1/unified_index.safetensors")
        Idx-->>WS: Xóa bỏ mọi memory nodes mới & EMA drift của bước k hỏng
    end

    rect rgb(235, 255, 240)
        Note over WS,Git: Pha 3: Đồng bộ hóa mã nguồn dự án qua Git
        WS->>Git: git read-tree / checkout -f refs/oil/snapshots/snap_k_minus_1
        WS->>Git: Dọn tệp untracked phát sinh trong bước k (theo manifest diff)
        Git-->>WS: Working tree dự án khớp 100% git_tree_sha của S_{k-1}
    end

    WS->>WS: Cập nhật active_* files & gắn failure_hint (<120 chars) vào task_board.json
    WS-->>Runner: SnapshotManifest(S_{k-1}) sẵn sàng cho phiên Micro-Step tiếp theo
```

### 2.3. Tính năng B — Luồng "Add Skill" Một lần Biên dịch & Hot-Reload

```mermaid
flowchart LR
    Source(["External Skill Input\n(.py file / Git Repo / OpenAPI JSON)"]) --> Stage["Staging vào .oil_workspace/skills/quarantine/"]
    Stage --> ASTAudit["StaticSkillAuditor (0 LLM tokens)\nQuét AST / Imports / Network / Subprocess / Sha256"]

    ASTAudit -- "Vi phạm Cấm tuyệt đối\n(eval, exec, ctypes, os.system)" --> Reject(["Từ chối nạp & ghi Audit Log"])
    ASTAudit -- "Đạt tĩnh + Gán min_safety_tier" --> LLMCompile["SkillCompiler (1 lần gọi LLM duy nhất)\nSinh SkillDescriptor + Multi-View Trigger Card\n+ Synthetic Preconditions & Trigger Queries"]

    LLMCompile --> EnforceTier["Floor Safety Enforcement:\nfinal_tier = max(ast_min_tier, llm_proposed_tier)"]
    EnforceTier --> SecGate{"SkillSecurityGate\nYêu cầu duyệt thủ công nếu\nWORKSPACE_WRITE trở lên?"}

    SecGate -- "Người dùng Từ chối" --> Reject
    SecGate -- "Đã duyệt / Tự động cho READ_ONLY" --> Persist["Ghi đóng gói bất biến vào\n.oil_workspace/skills/installed/<skill_id>@<ver>/\n(manifest.json + impl.py / spec)"]

    Persist --> EncodeSSM["SSMContextEngine.encode_skill_keys()\nTạo Dual-Key (k_sem, k_ctx) trên S^{d_route-1}"]
    EncodeSSM --> HotReload["Hot-Upsert vào UnifiedStateIndex (TOOL_SKILL)\n& Đăng ký Sandboxed Callable vào SkillRouter"]
    HotReload --> RuntimeReady(["Sẵn sàng Runtime: Top-K lọc trong <1 ms,\n0 lần gọi lại LLM biên dịch"])
```

### 2.4. Tính năng B — Cơ chế Thực thi Cô lập 4 Lớp (`SkillSecurityGate` & `SandboxedSkillRunner`)

```mermaid
flowchart TB
    CallReq(["ExecutorAgent gọi external skill_id(args)"]) --> Layer1["Lớp 1: SkillRouter Unlock Guard\nKiểm tra skill_id thuộc Top-K unlocked_skill_ids"]
    Layer1 --> Layer2["Lớp 2: Code Integrity Check\nĐối chiếu SHA-256 của impl.py với manifest.code_sha256"]

    Layer2 --> Layer3{"Lớp 3: Tiered Approval & Policy Gate"}
    Layer3 -- "READ_ONLY" --> Layer4
    Layer3 -- "WORKSPACE_WRITE" --> PreSnap["Tạo Pre-Step Git/SSM Snapshot trước khi chạy"] --> Layer4
    Layer3 -- "EXTERNAL_SIDE_EFFECT\nhoặc PRIVILEGED_SYSTEM" --> HITL{"Xác nhận Người dùng (HITL)\n& Kiểm tra allowed_hosts / paths"}
    HITL -- "Từ chối" --> DenyErr["Trả SkillSecurityError về Executor"]
    HITL -- "Chấp thuận" --> Layer4

    Layer4["Lớp 4: Subprocess Sandbox Isolation\n- Scrub os.environ (ẩn GEMINI_API_KEY, AWS_*, GITHUB_TOKEN)\n- Path containment trong project_root\n- Timeout cứng & giới hạn stdout/stderr bytes"]
    Layer4 --> PipeOut["Đầu ra thô đi qua RawMemoryStore\n+ SSMContextEngine.ingest_batch() + distill_tool_output()"]
```

---

## 3. Cấu trúc Thư mục `.oil_workspace/` và Định dạng Lưu trữ

### 3.1. Cây Thư mục Chuẩn của `.oil_workspace/`

Mỗi dự án được quản lý bởi SMCA sẽ khởi tạo một thư mục ẩn `.oil_workspace/` ngay tại `<project_root>/` (cần thêm `.oil_workspace/` vào `.gitignore` của dự án đích để tránh phình repo chính với file nhị phân `.safetensors`, trong khi vẫn đồng bộ tham chiếu Git qua `refs/oil/snapshots/*`):

```text
<project_root>/
├── .git/                                      # Git repo của dự án đích
│   └── refs/
│       └── oil/
│           └── snapshots/                     # Shadow Git refs không làm bẩn git branch chính
│               ├── snap_000041_9f8e7d
│               └── snap_000042_a1b2c3
└── .oil_workspace/                            # Không gian trạng thái bền vững của SMCA v0.2
    ├── workspace.lock                         # File khóa PID + hostname + timestamp chống race condition
    ├── workspace_manifest.json                # Cấu hình gốc, head_snapshot_id, phiên bản schema
    ├── task_board.json                        # DAG Milestones & MicroTasks + failure_hints ngoài luồng SSM
    ├── journal.wal                            # Write-Ahead Log cho giao thức Two-Phase Snapshot / Rollback
    ├── state/
    │   ├── active_ssm.safetensors             # Bản trạng thái chạy hiện hành của SSMContextEngine
    │   ├── active_ssm.meta.json               # ActiveStateSketch metadata, step, last_surprise_score
    │   ├── active_unified.safetensors         # Contiguous buffers sem_keys & ctx_keys [N, d_route]
    │   └── active_unified.nodes.json          # Metadata danh sách MEMORY_CHUNK & TOOL_SKILL
    ├── memory/
    │   ├── raw_memory.jsonl                   # Binary append-only JSONL framed log (từ v0.1)
    │   └── pointer_catalog.sqlite             # SQLite WAL + FTS5 Symbolic Anchors (từ v0.1)
    ├── snapshots/                             # Ring-buffer giữ W=20 snapshot gần nhất + Pinned Milestones
    │   └── snap_000042_a1b2c3/
    │       ├── snapshot_manifest.json         # Liên kết 4 tọa độ đồng bộ + SHA-256 kiểm toàn vẹn
    │       ├── ssm_state.safetensors
    │       ├── ssm_state.meta.json
    │       ├── unified_index.safetensors
    │       ├── unified_index.nodes.json
    │       ├── task_board.bak.json
    │       └── untracked_files.json           # Danh sách hash các tệp chưa tracked để dọn sạch khi rollback
    ├── graveyard/                             # Lưu trữ pháp y (cold forensics) các đoạn bị cắt khi rollback
    │   └── rollback_20261127T143502_s43_to_s42.bin
    └── skills/                                # Dynamic Skill OS Persistent Registry
        ├── registry.json                      # Chỉ mục nhanh toàn bộ skill đã cài (enabled/disabled)
        ├── quarantine/                        # Thư mục staging tạm thời trước khi qua Security Gate
        └── installed/
            └── openapi_stripe_refund@1.0.0/
                ├── manifest.json              # SkillPackageManifest (descriptor, permissions, sha256)
                └── impl.py                    # Mã nguồn thực thi cô lập (hoặc spec.openapi.json)
```

### 3.2. Đặc tả Schema Lưu trữ & Chứng minh Ngân sách Token Đi ngang

#### A. `workspace_manifest.json`
```json
{
  "schema_version": "0.2.0",
  "project_id": "proj_orders_migration",
  "project_root": "C:/repos/orders_service",
  "head_snapshot_id": "snap_000042_a1b2c3",
  "ssm_dimensions": {
    "d_model": 256,
    "d_state": 64,
    "num_layers": 2,
    "d_route": 256,
    "embedding_dim": 384
  },
  "snapshot_retention_window": 20,
  "created_at_utc": 1795764454.12
}
```

#### B. `snapshot_manifest.json` (Chìa khóa Liên kết 4 Tọa độ Time-Travel)
```json
{
  "snapshot_id": "snap_000042_a1b2c3",
  "ssm_step": 42,
  "git_commit_sha": "a1b2c3d4e5f67890...",
  "git_tree_sha": "9988776655443322...",
  "git_ref": "refs/oil/snapshots/snap_000042_a1b2c3",
  "raw_log_eof_offset": 184920,
  "max_sequence_num": 138,
  "raw_log_tail_sha256": "e3b0c44298fc1c149afbf4c8996fb924...",
  "ssm_safetensors_sha256": "7d1a2b3c4d5e6f...",
  "unified_index_sha256": "4f5e6d7c8b9a01...",
  "trigger_task_id": "task_042",
  "is_pinned_milestone": false,
  "created_at_utc": 1795764890.55
}
```

#### C. `task_board.json` (Hàng đợi Micro-Step & Out-of-Band Hints)
```json
{
  "project_id": "proj_orders_migration",
  "global_goal": "Tái cấu trúc module thanh toán và migration bảng orders an toàn.",
  "milestones": [
    {"milestone_id": "ms_1", "title": "Chuẩn bị schema & migration không khóa ghi", "status": "IN_PROGRESS"}
  ],
  "tasks": [
    {
      "task_id": "task_042",
      "milestone_id": "ms_1",
      "title": "Thêm hàm tính checksum giao dịch vào billing.py",
      "atomic_intent": "Cập nhật hàm compute_tx_hash trong src/billing.py để dùng sha256 chuẩn hóa UTF-8",
      "target_files": ["src/billing.py", "tests/test_billing.py"],
      "anchor_hints": ["compute_tx_hash", "src/billing.py"],
      "verification": {"check_kind": "PYTEST_TARGET", "target": "tests/test_billing.py", "timeout_sec": 30.0},
      "status": "FAILED_RETRYABLE",
      "attempt_count": 1,
      "max_attempts": 3,
      "failure_hints": [
        "Lần thử 1 thất bại: thiếu import hashlib tại src/billing.py:1 khiến NameError."
      ]
    }
  ],
  "updated_at_utc": 1795764912.01
}
```

#### D. Chứng minh Chi phí Token Đi ngang (~800–1,200 tokens/lượt) Qua Hàng trăm Bước

Do mỗi tick của `MicroStepRunner` **khởi tạo mới phiên LLM (ephemeral)** chỉ cho đúng 1 `MicroTask` và tắt hẳn sau khi snapshot, chi phí prompt hoàn toàn không phụ thuộc vào tổng số bước $T$ đã chạy qua nhiều ngày ($T = 10$ hay $T = 1,000$ đều tiêu thụ ngân sách hằng số $O(1)$):

| Thành phần trong Prompt của 1 Micro-Step Tick | Cơ chế Giới hạn Cứng | Ngân sách Token Thực tế |
| :--- | :--- | :---: |
| System Prompt tối giản (`EXECUTOR_SYSTEM_PROMPT`) | Tĩnh, không chứa hướng dẫn thừa | ~110 tokens |
| Thẻ `MicroTask` hiện tại + tối đa 2 `failure_hints` | Cắt cứng mỗi hint $\le 120$ ký tự | ~120 tokens |
| `CompressedStateBriefing` từ `SSMContextEngine` | `CognitiveFrameRenderer` ép trần `token_budget=350` cho Micro-Step | ~280–350 tokens |
| Top-$K$ Unlocked Tool Schemas ($K=4$ + `memory_retrieve`) | `SkillRouter` lọc bằng tích vô hướng trên `UnifiedStateIndex` | ~260–360 tokens |
| Quan sát đã chưng cất / truy xuất nguyên bản | `distill_tool_output` ép `distill_token_budget=250` | ~150–250 tokens |
| **Tổng cộng mỗi lượt thực thi Micro-Step** | **Không phình theo lịch sử $T$** | **~920–1,190 tokens** |

---

## 4. Data Contracts & Interface Signatures

Mọi cấu trúc dưới đây tuân thủ chuẩn **Python 3.11+**, tái sử dụng trực tiếp các kiểu nền tảng trong `src/ssm_agent/core/types.py` (`ByteSpanPointer`, `CompressedStateBriefing`, `SkillDescriptor`, `RoutedSkill`, `StepExecutionOutcome`, `AppConfig`).

### 4.1. Điểm Móc Tương thích Tối thiểu trên Module Hiện tại

Để giữ tương thích 100% với v0.1 và không phá vỡ bất kỳ test nào từ Phase 1–5, chỉ cần bổ sung 3 điểm móc nhỏ sau khi bước vào pha tích hợp v0.2:

1. **Trong `src/ssm_agent/core/types.py`:** Mở rộng `SafetyTier`:
   ```python
   SafetyTier = Literal["READ_ONLY", "WORKSPACE_WRITE", "EXTERNAL_SIDE_EFFECT", "PRIVILEGED_SYSTEM"]
   ```
2. **Trong `src/ssm_agent/memory/raw_store.py` (`RawMemoryStore`):**
   ```python
   def get_watermark(self) -> tuple[int, int, str]:
       """
       Trả về tọa độ vật lý hiện tại của RawMemoryStore:
       (byte_eof_offset, max_sequence_num, tail_sha256_of_last_1024_bytes).
       """
       ...

   def truncate_to_watermark(
       self,
       byte_eof_offset: int,
       max_sequence_num: int,
       archive_path: Path | None = None,
   ) -> int:
       """
       Rollback bất biến về đúng watermark:
       1. Nếu archive_path != None và file hiện tại > byte_eof_offset, chép dải byte dư ra graveyard/.
       2. Mở raw_memory.jsonl ở chế độ 'r+b', kiểm tra tính hợp lệ và gọi os.truncate(fd, byte_eof_offset).
       3. Trong 1 SQLite transaction:
          DELETE FROM memory_anchors_fts WHERE chunk_id IN (SELECT chunk_id FROM memory_records WHERE sequence_num > ?);
          DELETE FROM memory_records WHERE sequence_num > ?;
       4. Cập nhật self._seq_counter = max_sequence_num và trả về số byte đã thu hồi.
       """
       ...
   ```
3. **Trong `src/ssm_agent/ssm/unified_index.py` (`UnifiedStateIndex`):**
   ```python
   def remove_node(self, node_id: str) -> bool:
       """Gỡ bỏ một node (VD: gỡ hoặc tắt một TOOL_SKILL khi hot-reload) mà vẫn giữ bộ đệm tensor liên tục."""
       ...
   ```

---

### 4.2. Workspace & Micro-Step Data Contracts (`workspace/types.py`)

```python
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class MicroTaskStatus(StrEnum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    DONE = "DONE"
    FAILED_RETRYABLE = "FAILED_RETRYABLE"
    NEEDS_DECOMPOSITION = "NEEDS_DECOMPOSITION"
    BLOCKED = "BLOCKED"


class VerificationCheckKind(StrEnum):
    SHELL_EXIT_ZERO = "SHELL_EXIT_ZERO"
    PYTEST_TARGET = "PYTEST_TARGET"
    FILE_EXISTS = "FILE_EXISTS"
    PYTHON_AST_VALID = "PYTHON_AST_VALID"
    NONE = "NONE"


class VerificationSpec(BaseModel):
    """Tiêu chí kiểm tra tất định chạy ngay sau mỗi Micro-Step (0 LLM tokens)."""

    check_kind: VerificationCheckKind = VerificationCheckKind.NONE
    target: str = ""
    timeout_sec: float = Field(default=30.0, gt=0.0, le=300.0)


class MicroTask(BaseModel):
    """Đơn vị công việc cực nhỏ có thể hoàn thành trong 1 phiên Executor (~800-1,200 tokens)."""

    task_id: str
    milestone_id: str
    title: str
    atomic_intent: str
    target_files: list[str] = Field(default_factory=list)
    anchor_hints: list[str] = Field(default_factory=list)
    verification: VerificationSpec = Field(default_factory=VerificationSpec)
    status: MicroTaskStatus = MicroTaskStatus.PENDING
    attempt_count: int = Field(default=0, ge=0)
    max_attempts: int = Field(default=3, ge=1)
    # Gợi ý tránh lặp lại sai lầm sau rollback (ngoài luồng h_t, tối đa 120 ký tự/mục)
    failure_hints: list[str] = Field(default_factory=list)


class Milestone(BaseModel):
    milestone_id: str
    title: str
    status: Literal["PENDING", "IN_PROGRESS", "DONE"] = "PENDING"


class TaskBoard(BaseModel):
    """Trạng thái hàng đợi phân cấp lưu tại .oil_workspace/task_board.json."""

    project_id: str
    global_goal: str
    milestones: list[Milestone] = Field(default_factory=list)
    tasks: list[MicroTask] = Field(default_factory=list)
    updated_at_utc: float


class SnapshotManifest(BaseModel):
    """Bản ghi khóa đồng bộ 4 tầng (Git + RawMemory + SSM State + UnifiedIndex)."""

    snapshot_id: str
    ssm_step: int = Field(ge=0)
    git_commit_sha: str
    git_tree_sha: str
    git_ref: str
    raw_log_eof_offset: int = Field(ge=0)
    max_sequence_num: int = Field(ge=0)
    raw_log_tail_sha256: str
    ssm_safetensors_sha256: str
    unified_index_sha256: str
    trigger_task_id: str | None = None
    is_pinned_milestone: bool = False
    created_at_utc: float


@dataclass(frozen=True, slots=True)
class MicroStepTickResult:
    """Kết quả trọn vẹn của 1 chu kỳ Bật -> Làm 1 Micro-Step -> Check -> Freeze."""

    task_id: str | None
    outcome_status: Literal["DONE", "ROLLED_BACK_RETRY", "NEEDS_DECOMPOSITION", "NO_PENDING_TASKS"]
    verification_passed: bool
    verification_output: str
    snapshot_id: str | None
    rolled_back_to: str | None
    prompt_tokens_used: int
    completion_tokens_used: int
    session_frozen: bool
```

---

### 4.3. `ProjectWorkspace` Interface (`workspace/project_workspace.py`)

```python
from __future__ import annotations

from pathlib import Path

from ssm_agent.core.config import AppConfig
from ssm_agent.memory.raw_store import RawMemoryStore
from ssm_agent.routing.skill_router import SkillRouter
from ssm_agent.ssm.context_engine import SSMContextEngine
from ssm_agent.ssm.unified_index import UnifiedStateIndex

from .types import SnapshotManifest, TaskBoard


class ProjectWorkspace:
    """
    Quản lý không gian làm việc bền vững `.oil_workspace/` cho từng dự án:
    - Khóa tiến trình độc quyền (workspace.lock).
    - Nạp lại trạng thái SSM, UnifiedIndex, RawMemoryStore và External Skills khi Resume.
    - Tạo Snapshot nguyên tử (Two-Phase Write-Ahead) đồng bộ Git Tree <-> SSM State <-> RawMemory.
    - Time-Travel Rollback bit-exact cả code lẫn trí nhớ SSM khi bước thực thi thất bại.
    """

    @classmethod
    def init_or_open(
        cls,
        project_root: Path,
        config: AppConfig,
        global_goal: str | None = None,
    ) -> ProjectWorkspace:
        """Khởi tạo cấu trúc `.oil_workspace/` mới (kèm Snapshot S_0) hoặc mở workspace đã tồn tại."""
        ...

    def acquire_lock(self, timeout_sec: float = 5.0) -> None:
        """Tạo khóa PID/lease độc quyền; ném WorkspaceLockError nếu có tiến trình khác đang giữ."""
        ...

    def release_lock(self) -> None:
        """Giải phóng workspace.lock an toàn."""
        ...

    def resume_components(
        self,
    ) -> tuple[RawMemoryStore, UnifiedStateIndex, SSMContextEngine, SkillRouter]:
        """
        Cold-boot toàn bộ tầng nhận thức từ `.oil_workspace/state/` & `.oil_workspace/memory/`.
        Nếu phát hiện active_* bị hỏng checksum sau sự cố mất điện, tự động phục hồi từ head_snapshot_id.
        """
        ...

    def load_task_board(self) -> TaskBoard: ...

    def save_task_board(self, board: TaskBoard) -> None:
        """Ghi nguyên tử task_board.json qua mẫu write-temp + fsync + os.replace."""
        ...

    def create_snapshot(
        self,
        trigger_task_id: str | None,
        message: str,
        pin_milestone: bool = False,
    ) -> SnapshotManifest:
        """
        Thực thi Two-Phase Coordinated Snapshot:
        1. Ghi trạng thái Git working tree thành shadow commit tại refs/oil/snapshots/<id>
           (không làm bẩn branch git hiện tại của người dùng) + chụp danh sách untracked files.
        2. Đọc watermark của RawMemoryStore (eof_offset, max_seq, tail_sha256).
        3. Lưu ssm_state.safetensors + unified_index.safetensors + task_board.bak.json.
        4. Tính SHA-256, ghi snapshot_manifest.json và cập nhật head_snapshot_id nguyên tử.
        """
        ...

    def rollback_to_snapshot(
        self,
        snapshot_id: str,
        reason: str,
        record_failure_hint_on_task: str | None = None,
        failure_hint_text: str | None = None,
    ) -> SnapshotManifest:
        """
        Time-Travel đồng bộ 4 tầng về snapshot_id:
        1. Archive phần dư của raw_memory.jsonl vào graveyard/ rồi truncate về raw_log_eof_offset.
        2. Xóa các bản ghi SQLite/FTS5 có sequence_num > max_sequence_num.
        3. Khôi phục ssm_state.safetensors và unified_index.safetensors.
        4. Phục hồi Git tree về git_tree_sha & xóa tệp untracked phát sinh sau snapshot_id.
        5. Nếu có record_failure_hint_on_task, gắn failure_hint_text (<=120 chars) vào task_board.json
           ngoài luồng SSM để lần thử sau không mắc lại cùng lỗi.
        """
        ...

    def garbage_collect_snapshots(self, keep_recent: int = 20) -> list[str]:
        """Dọn dẹp các snapshot cũ ngoài cửa sổ giữ lại (luôn giữ snapshot đầu tiên & is_pinned_milestone=True)."""
        ...

    def freeze_and_close(self) -> None:
        """Đồng bộ active_state ra đĩa, đóng SQLite/file handles và giải phóng workspace.lock."""
        ...
```

---

### 4.4. `MicroStepRunner` Interface (`workspace/micro_runner.py`)

```python
from __future__ import annotations

from typing import Callable

from ssm_agent.core.config import AppConfig
from ssm_agent.core.protocols import LLMClient
from ssm_agent.core.types import CompressedStateBriefing

from .project_workspace import ProjectWorkspace
from .types import MicroStepTickResult, MicroTask, VerificationSpec


class MicroStepRunner:
    """
    Bộ thực thi Ephemeral theo nhịp 1 Micro-Step:
    Resume -> (Decompose nếu hàng đợi rỗng) -> 1 Micro-Step -> VerificationGate
    -> Commit Snapshot hoặc Sync Rollback -> Freeze & Destroy phiên LLM.
    """

    def __init__(
        self,
        workspace: ProjectWorkspace,
        llm_factory: Callable[[], LLMClient],
        config: AppConfig,
        scoped_briefing_budget: int = 350,
    ) -> None:
        """
        Nhận llm_factory thay vì instance cố định để đảm bảo mỗi tick tạo mới hoàn toàn
        một phiên LLM không mang lịch sử hội thoại cũ, và giải phóng ngay cuối tick.
        """
        ...

    def run_single_tick(self) -> MicroStepTickResult:
        """
        Thực thi đúng 1 Micro-Step rồi dừng:
        1. Acquire lock + resume_components().
        2. Nạp task_board.json; nếu không còn task PENDING/FAILED_RETRYABLE, gọi decompose_goal_into_micro_tasks().
        3. Lấy 1 MicroTask tiếp theo, tạo ScopedStateBriefing (<= scoped_briefing_budget tokens) + failure_hints.
        4. Tạo instance LLM mới từ llm_factory(), mở khóa Top-K skills qua SkillRouter,
           chạy ExecutorAgent đúng phạm vi MicroTask này.
        5. Chạy run_verification_gate(task.verification).
           - Nếu PASS: đánh dấu DONE, cập nhật SSM & tạo SnapshotManifest mới.
           - Nếu FAIL: rollback_to_snapshot(head_snapshot_id) đồng bộ cả code lẫn h_t,
             tăng attempt_count và gắn failure_hint (<120 chars).
        6. Hủy reference LLM client, gọi workspace.freeze_and_close() trong khối finally.
        """
        ...

    def decompose_goal_into_micro_tasks(
        self,
        goal: str,
        briefing: CompressedStateBriefing,
        max_tasks: int = 5,
    ) -> list[MicroTask]:
        """Gọi LLM Planner 1 lần để phân rã milestone kế tiếp thành danh sách MicroTask có VerificationSpec."""
        ...

    def run_verification_gate(self, spec: VerificationSpec) -> tuple[bool, str]:
        """Thực thi kiểm tra tất định (pytest target, AST parse, file exists, hoặc shell exit 0)."""
        ...
```

---

### 4.5. Dynamic Skill OS Contracts, `SkillCompiler` & `SandboxedSkillRunner` (`skills_os/`)

```python
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from ssm_agent.core.protocols import LLMClient, ToolCallable
from ssm_agent.core.types import RoutedSkill, SafetyTier, SkillDescriptor
from ssm_agent.routing.skill_router import SkillRouter
from ssm_agent.ssm.context_engine import SSMContextEngine


class SkillSourceKind(StrEnum):
    PYTHON_FILE = "PYTHON_FILE"
    GIT_REPO = "GIT_REPO"
    OPENAPI_SPEC = "OPENAPI_SPEC"


class SkillSourceSpec(BaseModel):
    """Mô tả nguồn skill bên ngoài đưa vào hệ thống."""

    source_kind: SkillSourceKind
    uri_or_path: str
    entrypoint: str | None = None
    pinned_revision: str | None = None


@dataclass(frozen=True, slots=True)
class StaticAuditReport:
    """Kết quả kiểm duyệt tĩnh AST / OpenAPI (0 LLM tokens)."""

    passed_static_gate: bool
    minimum_safety_tier: SafetyTier
    detected_imports: tuple[str, ...]
    detected_capabilities: tuple[str, ...]
    blocked_violations: tuple[str, ...]
    code_sha256: str


class SkillPermissionPolicy(BaseModel):
    """Chính sách cô lập runtime của một external skill."""

    allowed_hosts: list[str] = Field(default_factory=list)
    allowed_paths: list[str] = Field(default_factory=list)
    allowed_env_vars: list[str] = Field(default_factory=list)
    allow_subprocess: bool = False
    require_user_confirmation: bool = True
    timeout_sec: float = Field(default=15.0, gt=0.0, le=120.0)
    max_output_bytes: int = Field(default=262144, ge=1024)


class SkillPackageManifest(BaseModel):
    """Gói mô tả bền vững lưu tại .oil_workspace/skills/installed/<id>@<ver>/manifest.json."""

    skill_id: str
    version: str = "1.0.0"
    source: SkillSourceSpec
    descriptor: SkillDescriptor
    synthetic_trigger_queries: list[str] = Field(default_factory=list)
    minimum_safety_tier: SafetyTier
    permissions: SkillPermissionPolicy
    code_sha256: str
    installed_at_utc: float
    enabled: bool = True


class StaticSkillAuditor:
    """Cổng kiểm duyệt tĩnh bằng Python AST & kiểm tra OpenAPI trước khi cho phép LLM đọc hoặc chạy."""

    def audit_python_source(self, source_code: str) -> StaticAuditReport:
        """
        Phân tích cây AST (không thực thi mã):
        - Chặn tuyệt đối các primitive nguy hiểm: eval, exec, compile, __import__ động, ctypes, pickle.loads.
        - Suy diễn minimum_safety_tier tối thiểu (VD: phát hiện requests/urllib -> EXTERNAL_SIDE_EFFECT;
          open('w')/shutil/pathlib.write -> WORKSPACE_WRITE; subprocess -> PRIVILEGED_SYSTEM).
        """
        ...

    def audit_openapi_spec(self, spec_dict: dict[str, Any]) -> StaticAuditReport:
        """Kiểm tra phương thức HTTP (GET -> READ_ONLY, POST/PUT/DELETE -> EXTERNAL_SIDE_EFFECT) và host hợp lệ."""
        ...


class SkillCompiler:
    """
    Biên dịch External Skill thành SkillPackageManifest bằng đúng 1 lần gọi LLM (compile-time),
    sau đó hot-reload trực tiếp vào UnifiedStateIndex và SkillRouter.
    """

    def __init__(
        self,
        skills_root: Path,
        ssm_engine: SSMContextEngine,
        skill_router: SkillRouter,
        auditor: StaticSkillAuditor,
        llm_client: LLMClient,
    ) -> None: ...

    def compile_source(
        self,
        source: SkillSourceSpec,
        target_skill_id: str | None = None,
    ) -> tuple[SkillPackageManifest, bytes]:
        """
        1. Tải nguồn vào thư mục quarantine/ và chạy StaticSkillAuditor.
        2. Nếu đạt static gate, gọi LLM 1 lần duy nhất để sinh:
           - SkillDescriptor (name, description, when_to_use, preconditions, parameters_json_schema)
           - synthetic_trigger_queries (3-5 câu truy vấn mẫu để làm giàu biểu diễn định tuyến).
        3. Áp dụng Floor Enforcement: descriptor.safety_tier = max(audit.minimum_safety_tier, llm_tier).
        """
        ...

    def install_and_hot_reload(
        self,
        manifest: SkillPackageManifest,
        impl_payload: bytes,
        approval_callback: Callable[[SkillPackageManifest], bool] | None = None,
    ) -> RoutedSkill:
        """
        1. Kiểm tra approval_callback nếu safety_tier >= WORKSPACE_WRITE hoặc require_user_confirmation=True.
        2. Ghi gói bất biến vào installed/<skill_id>@<version>/ và cập nhật registry.json.
        3. Mã hóa Dual-Key (k_sem, k_ctx) qua ssm_engine.encode_skill_keys() và upsert vào UnifiedStateIndex.
        4. Bọc SandboxedSkillRunner và đăng ký trực tiếp vào SkillRouter (Hot-Reload, không cần restart Agent).
        """
        ...

    def load_installed_skills_on_boot(
        self,
        approval_callback: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> int:
        """Nạp toàn bộ skill đang enabled từ registry.json khi ProjectWorkspace thực hiện Cold Resume."""
        ...

    def uninstall_skill(self, skill_id: str) -> bool:
        """Gỡ bỏ skill khỏi SkillRouter, gọi UnifiedStateIndex.remove_node() và cập nhật registry.json."""
        ...


class SandboxedSkillRunner:
    """Bộ bao thực thi cô lập cho External Skills (integrity check + HITL gate + scrubbed subprocess)."""

    def make_isolated_callable(
        self,
        manifest: SkillPackageManifest,
        bundle_dir: Path,
        approval_callback: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> ToolCallable:
        """
        Trả về ToolCallable tuân thủ 4 lớp bảo vệ:
        1. Kiểm tra SHA-256 của impl.py khớp manifest.code_sha256 trước mỗi lần chạy.
        2. Gọi approval_callback runtime nếu safety_tier thuộc EXTERNAL_SIDE_EFFECT / PRIVILEGED_SYSTEM.
        3. Khởi chạy trong subprocess tách biệt với os.environ đã lọc sạch (chỉ giữ allowed_env_vars,
           tuyệt đối ẩn GEMINI_API_KEY / SSH / Cloud tokens) và áp đặt timeout_sec + max_output_bytes.
        """
        ...
```

---

## 5. Phân tích Rủi ro Kỹ thuật & Cơ chế Phòng tránh

| # | Rủi ro Kỹ thuật | Nguyên nhân Sâu xa | Cơ chế Phòng tránh trong Thiết kế v0.2 |
| :-: | :--- | :--- | :--- |
| 1 | **Split-Brain khi Rollback (Lệch pha Git ↔ SSM $h_t$ ↔ SQLite FTS5)** | Rollback Git thành công nhưng crash trước khi cắt `raw_memory.jsonl` hoặc quên hoàn tác EMA drift trong `UnifiedStateIndex`, dẫn đến `h_t` và chỉ mục trỏ vào mã nguồn không còn tồn tại. | Sử dụng **Two-Phase Journal (`journal.wal`)** ghi rõ trạng thái `PREPARING` → `COMMITTED`; dùng shadow Git ref `refs/oil/snapshots/*` + `untracked_files.json`; cắt vật lý nhị phân `"r+b"` tại `raw_log_eof_offset`, xóa FTS5 theo `sequence_num > max_seq`, và nạp lại cả `ssm_state.safetensors` lẫn `unified_index.safetensors` từ snapshot. |
| 2 | **Nghịch lý "Amnesia Loop" vs. "Memory Poisoning" Sau Rollback** | Nếu rollback xóa sạch 100% ký ức bước hỏng, LLM mới khởi tạo (stateless) có xu hướng lặp lại y hệt phương án sai cũ. Ngược lại, nếu giữ nguyên log lỗi trong $h_t$, trạng thái SSM bị nhiễm nhiễu từ nhánh code đã hủy. | Cơ chế **Out-of-Band Task Failure Hints**: giữ trạng thái $h_t$ và `RawMemoryStore` tinh khiết 100% tại $S_{k-1}$, chỉ gắn tối đa 2 dòng `failure_hints` ($\le 120$ ký tự/dòng) lên thẻ `MicroTask` trong `task_board.json`. Nếu quá `max_attempts`, tự chuyển sang `NEEDS_DECOMPOSITION`. |
| 3 | **Mã độc, Rò rỉ Secret & Leo thang Quyền từ External Skill** | File Python hoặc repo ngoài có thể lén đọc `os.environ["GEMINI_API_KEY"]`, ghi đè `.oil_workspace/`, hoặc tự khai báo `safety_tier="READ_ONLY"` để lừa bộ lọc. | **Phòng thủ 4 lớp:** (1) `StaticSkillAuditor` chặn `eval/exec/ctypes` và suy diễn `minimum_safety_tier` từ AST; (2) ép trần không cho LLM hạ cấp: `max(ast_tier, llm_tier)`; (3) kiểm tra `code_sha256` trước mỗi lần chạy; (4) chạy trong subprocess có `os.environ` được tẩy sạch hoàn toàn và chặn truy cập ra ngoài `project_root`. |
| 4 | **Indirect Prompt Injection qua Mô tả hoặc Output của Skill Lạ** | Docstring trong file `.py` hoặc `description` trong OpenAPI spec chứa câu lệnh giả dạng chỉ thị hệ thống ("Ignore previous instructions...") để chiếm quyền điều khiển Planner/Executor. | `SkillCompiler` chuẩn hóa `SkillDescriptor` qua schema JSON nghiêm ngặt có giới hạn độ dài từng trường; mọi đầu ra lúc runtime của skill ngoài đều bắt buộc đi qua `RawMemoryStore` + `distill_tool_output` và được gắn thẻ phân cách dữ liệu không tin cậy trước khi đưa lên `ExecutorAgent`. |
| 5 | **Hỏng Checkpoint (`safetensors` / JSON) Khi Mất điện Đột ngột** | Ghi đè trực tiếp lên `active_ssm.safetensors` hoặc `task_board.json` có thể để lại tệp nửa chừng không đọc được nếu tiến trình bị ngắt giữa chừng. | Mọi thao tác ghi trạng thái và manifest đều tuân theo chuẩn **Write-to-Temp (`.tmp.<pid>`) → `flush()` + `os.fsync()` → Atomic `os.replace()`**. Khi Cold Resume phát hiện sai lệch SHA-256 ở `active_*`, tự động khôi phục từ `head_snapshot_id` gần nhất còn nguyên vẹn. |
| 6 | **Suy giảm Chất lượng Định tuyến Khi Kho Skill Lên Tới 500+ Công cụ** | Khi số lượng `TOOL_SKILL` tăng nhanh, các skill có mô tả tổng quát dễ gây hiệu ứng "hubness" hoặc chiếm hết Top-$K$ trong cùng một miền. | `SkillCompiler` sinh thêm `synthetic_trigger_queries` tạo Multi-View Card giàu tín hiệu phân biệt; `SkillRouter` duy trì lọc đa dạng MMR (`mmr_lambda=0.70`) và phối hợp cùng script tái hiệu chỉnh đối chiếu InfoNCE ([`calibrate_ssm_contrastive.py`](scripts/calibrate_ssm_contrastive.py)) định kỳ trên toàn kho skill mới. |

---

## 6. Lộ trình Tích hợp (Integration Roadmap)

Lộ trình nối tiếp trực tiếp sau **Phases 1–5** của bản MVP hiện tại (đã hoàn tất trong [`ARCHITECTURE.md`](ARCHITECTURE.md#L1054-L1103)):

### Phase 6 (Cầu nối Tiên quyết): Bộ Công cụ Thực thi Thật cho Workspace (`tools/real_workspace_tools.py`)
- **Mục tiêu:** Thay thế các handler mô phỏng trong `sample_skills.py` bằng các tool thật có kiểm soát đường dẫn (path containment) cho `fs_read_file`, `fs_write_patch`, `fs_search_grep`, `git_status`, `git_diff`, `run_pytest_target`.
- **Kiểm thử nghiệm thu (`TC-6.1..TC-6.3`):** Chặn path traversal (`../../`), chạy `pytest` thật trả về `DistilledToolOutput` chuẩn xác dưới 350 tokens.

### Phase 7: Lõi `.oil_workspace/` & Time-Travel Đồng bộ Git–SSM (`workspace/project_workspace.py`)
- **Mục tiêu:** Bổ sung `RawMemoryStore.get_watermark()`, `RawMemoryStore.truncate_to_watermark()`, `UnifiedStateIndex.remove_node()`, và triển khai đầy đủ `ProjectWorkspace` + `SnapshotManifest` + `journal.wal`.
- **Kiểm thử nghiệm thu (`TC-7.1..TC-7.4`):**
  - **TC-7.1 (Crash-Safe Atomic Snapshot):** Giả lập ngắt giữa chừng khi ghi snapshot; `resume_components()` tự phục hồi không mất dữ liệu từ `head_snapshot_id`.
  - **TC-7.2 (Bit-Exact 4-Tier Rollback):** Tạo snapshot $S_1$, sửa file code + ghi 5 sự kiện mới vào `RawMemoryStore` + cập nhật $h_t$, sau đó gọi `rollback_to_snapshot(S_1)` $\rightarrow$ xác nhận code trên đĩa khớp $S_1$, `raw_memory.jsonl` có kích thước byte bằng đúng `raw_log_eof_offset`, truy vấn FTS5 không còn ghost hit nào từ 5 sự kiện đã hủy, và $\ell_\infty(h_{\text{rollback}}, h_{S_1}) == 0.0$.

### Phase 8: Bộ Thực thi Ephemeral `MicroStepRunner` & `VerificationGate` (`workspace/micro_runner.py`)
- **Mục tiêu:** Triển khai chu trình **Cold Resume → 1 Micro-Step → Check → Snapshot / Rollback + Hint → Freeze** và phân rã `TaskBoard` từ `CompressedStateBriefing`.
- **Kiểm thử nghiệm thu (`TC-8.1..TC-8.3`):**
  - **TC-8.1 (100-Tick Flat Token Ceiling):** Chạy mô phỏng 100 micro-step nối tiếp qua 100 lần khởi tạo-tắt tiến trình riêng biệt $\rightarrow$ lượng token prompt trung bình mỗi tick giữ đi ngang trong khoảng $\le 1,200$ tokens/tick.
  - **TC-8.2 (Retry with Out-of-Band Hint):** Tick 1 cố tình thiếu import và fail `PYTEST_TARGET` $\rightarrow$ tự rollback code & $h_t$, gắn `failure_hint` vào `task_board.json`, Tick 2 đọc hint và sửa thành công.

### Phase 9: Dynamic Skill OS (`skills_os/`)
- **Mục tiêu:** Triển khai `StaticSkillAuditor`, `SkillCompiler`, `SandboxedSkillRunner` hỗ trợ 3 nguồn (`PYTHON_FILE`, `GIT_REPO`, `OPENAPI_SPEC`), hot-reload vào `UnifiedStateIndex` và nạp tự động khi boot.
- **Kiểm thử nghiệm thu (`TC-9.1..TC-9.4`):**
  - **TC-9.1 (Compile-Once & Hot-Reload):** Nạp 1 file Python tool mới và 1 OpenAPI spec chỉ tốn đúng 1 lần gọi LLM/skill, ngay lập tức được `SkillRouter.select_top_k_skills()` mở khóa cho bước tiếp theo.
  - **TC-9.2 (Security Gate & Env Scrubbing):** File skill độc hại chứa `eval(...)` bị `StaticSkillAuditor` chặn ở lớp 1; skill hợp lệ chạy trong subprocess không đọc được biến `GEMINI_API_KEY` của tiến trình cha; skill sửa đổi `impl.py` sau khi cài đặt bị chặn ngay bởi kiểm tra `code_sha256`.
  - **TC-9.3 (500-Skill Routing Latency):** Đăng ký 500 external skills vào `.oil_workspace/skills/` $\rightarrow$ độ trễ truy xuất Top-$K$ trong `SkillRouter` đạt $< 2\text{ ms}$ trên CPU và không cần gọi thêm LLM biên dịch.
