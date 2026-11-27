# ARCHITECTURE SPECIFICATION: SSM-Mediated Cognitive Agent (SMCA)

> **Document Status:** Blueprint v1.0 (Ready for Module Implementation)  
> **Role:** Principal AI Systems Architecture Specification  
> **Scope:** Kiến trúc hệ thống, cơ chế toán học, luồng dữ liệu, định nghĩa giao diện (Interfaces & Type Contracts), và lộ trình kiểm thử từng pha. Tài liệu này **không chứa mã nguồn triển khai chi tiết** để tách biệt rõ tầng thiết kế hệ thống và tầng thực thi của Coding Agent.

---

## Mục lục

1. [Tổng quan Triết lý Thiết kế & Động lực Kiến trúc](#1-tổng-quan-triết-lý-thiết-kế--động-lực-kiến-trúc)
2. [Sơ đồ Kiến trúc & Luồng Dữ liệu Khép kín](#2-sơ-đồ-kiến-trúc--luồng-dữ-liệu-khép-kín)
3. [Giải quyết 3 Nút thắt Kỹ thuật Trọng tâm](#3-giải-quyết-3-nút-thắt-kỹ-thuật-trọng-tâm)
   - [3.1. Lossy Compression vs. Exact Retrieval: Hippocampal State-to-Offset Pointer (HSOP)](#31-lossy-compression-vs-exact-retrieval-hippocampal-state-to-offset-pointer-hsop)
   - [3.2. Cầu nối Latent Space (SSM) ↔ Text Space (LLM)](#32-cầu-nối-latent-space-ssm--text-space-llm)
   - [3.3. Không gian Trạng thái Thống nhất (Unified State Manifold) cho Memory & Tool/Skill](#33-không-gian-trạng-thái-thống-nhất-unified-state-manifold-cho-memory--toolskill)
4. [Đề xuất Tech Stack cho bản MVP](#4-đề-xuất-tech-stack-cho-bản-mvp)
5. [Cấu trúc Thư mục Dự án (Directory Tree)](#5-cấu-trúc-thư-mục-dự-án-directory-tree)
6. [Đặc tả Module, Data Contracts & Function Signatures](#6-đặc-tả-module-data-contracts--function-signatures)
   - [6.1. Core Domain Data Contracts (`core/types.py`)](#61-core-domain-data-contracts-coretypespy)
   - [6.2. Core Protocols (`core/protocols.py`)](#62-core-protocols-coreprotocolspy)
   - [6.3. `RawMemoryStore` (`memory/raw_store.py`)](#63-rawmemorystore-memoryraw_storepy)
   - [6.4. `UnifiedStateIndex` (`ssm/unified_index.py`)](#64-unifiedstateindex-ssmunified_indexpy)
   - [6.5. `SSMContextEngine` (`ssm/context_engine.py`)](#65-ssmcontextengine-ssmcontext_enginepy)
   - [6.6. `SkillRouter` (`routing/skill_router.py`)](#66-skillrouter-routingskill_routerpy)
   - [6.7. `AgentOrchestrator` (`agents/orchestrator.py`)](#67-agentorchestrator-agentsorchestratorpy)
7. [Các Bất biến Hệ thống & Ràng buộc Kỹ thuật (System Invariants)](#7-các-bất-biến-hệ-thống--ràng-buộc-kỹ-thuật-system-invariants)
8. [Lộ trình Triển khai & Tiêu chí Kiểm thử (Implementation Roadmap)](#8-lộ-trình-triển-khai--tiêu-chí-kiểm-thử-implementation-roadmap)

---

## 1. Tổng quan Triết lý Thiết kế & Động lực Kiến trúc

Các kiến trúc AI Agent hiện tại thường rơi vào hai thái cực:
1. **Long-Context / Context-Stuffing Agent:** Nhồi toàn bộ lịch sử hội thoại, JSON schema của hàng chục công cụ (tools), và log đầu ra thô vào cửa sổ ngữ cảnh của LLM. Chi phí tính toán tăng bậc hai $O(L^2)$, bộ nhớ KV-cache phình to, xảy ra hiện tượng *Context Rot / Lost-in-the-Middle*, và nhiễu từ log thô làm suy giảm nghiêm trọng năng lực suy luận của LLM.
2. **Stateless Vector RAG Agent:** Truy xuất từng đoạn rời rạc dựa trên truy vấn tĩnh $q_t$. Cách tiếp cận này **mù trạng thái thời gian (temporally stateless)** — không nắm được chuỗi nhân quả của các bước thực thi trước đó, không biết lỗi nào đã được khắc phục và lỗi nào vẫn đang chặn tiến độ.

### Mô hình Nhận thức Phân tầng (Tri-Tier Cognitive Mediation)

Kiến trúc **SSM-Mediated Cognitive Agent (SMCA)** mô phỏng cơ chế phối hợp giữa Vỏ não (Cortex) và Hồi hải mã - Đồi thị (Hippocampus-Thalamus) bằng cách tách biệt tuyệt đối 3 tầng:

| Tầng Kiến trúc | Tương đương Nhận thức | Vai trò Hệ thống | Độ phức tạp mỗi bước |
| :--- | :--- | :--- | :--- |
| **`RawMemoryStore`** (Append-only Binary-Offset File) | **Episodic Neocortex** (Bộ nhớ sự kiện nguyên bản) | Lưu trữ **bất biến, không mất mát (lossless)** 100% sự kiện, dữ liệu thô, log của tool theo byte-offset chính xác trên đĩa. | $O(1)$ ghi tuần tự & $O(1)$ đọc theo `seek(offset)` |
| **`SSMContextEngine` + `SkillRouter`** (Selective State Space Layer) | **Hippocampal Index & Thalamic Gate** (Chỉ mục trạng thái & Cổng lọc chọn lọc) | Duy trì trạng thái ẩn đệ quy $h_t$ với độ phức tạp $O(1)$, nén mạch nhân quả cho Planner, định tuyến Top-$K$ Skill theo trạng thái, chưng cất đầu ra của Tool, và giải tham chiếu con trỏ ngược về `RawMemoryStore`. | $O(1)$ cập nhật trạng thái $h_t$; $O(N)$ tích vô hướng siêu nhẹ trên bộ nhớ chỉ mục |
| **`LLM Planner` & `LLM Executor`** | **Prefrontal Cortex** (Suy luận & Điều hành) | **Hoàn toàn không chạm vào file nhớ thô hay danh sách toàn bộ tool.** Chỉ làm việc trên ngữ cảnh siêu cô đọng (~500–1,200 tokens/lượt) đã được tầng SSM tinh lọc. | Phụ thuộc cửa sổ cố định $O(C_{\text{fixed}}^2)$ với $C_{\text{fixed}} \ll L_{\text{history}}$ |

---

## 2. Sơ đồ Kiến trúc & Luồng Dữ liệu Khép kín

### 2.1. Sơ đồ Tổng thể Vòng lặp Nhận thức Khép kín (Macro Architecture)

```mermaid
flowchart TB
    User(["User Input / Task Goal"]) --> Orch["AgentOrchestrator"]

    subgraph StorageTier["Tier 1: Lossless Raw Storage (Disk)"]
        RawLog[("RawMemoryStore\nraw_memory.jsonl (Binary Append-Only)")]
        Catalog[("Pointer Catalog (SQLite WAL)\nchunk_id -> byte_offset, byte_len, sha256, anchors")]
        RawLog --- Catalog
    end

    subgraph SSMTier["Tier 2: SSM Mediation Layer (Stateful O(1) Engine)"]
        Encoder["Frozen Dense Encoder + Meta Featurizer\nx_t in R^d_model"]
        SSMCore["Selective SSM Core (Mamba / S6 Block)\nh_t = A_bar_t * h_{t-1} + B_bar_t * x_t"]
        Sketch["Active State Attribution Sketch\nTracks surviving ||Phi_{t,i} B_bar_i x_i||"]
        Bridge["Latent-to-Text Bridge\nCognitive State Briefing Generator"]
        UniIdx["Unified State Manifold Index (S^{d_route - 1})\nJoint Memory Pointers + Skill Schemas"]
        Router["SkillRouter\n1. Latent Top-K Skill Triggering\n2. Salience-Guided Tool Distillation"]
    end

    subgraph LLMTier["Tier 3: Stateless-Call Reasoning Engines (LLM)"]
        Planner["LLM Planner\nReceives ONLY CompressedStateBriefing\n+ Capability Summary"]
        Executor["LLM Executor\nReceives ONLY Current PlanStep\n+ Unlocked Top-K Tool Schemas\n+ Distilled Observations"]
    end

    subgraph ExternalEnv["External Environment"]
        Tools["Registered Tools / Skills Execution\n(FS, Shell, Python, API, DB)"]
    end

    %% Ingestion & State Compression Flow (1)
    Orch -->|"1. Append Raw Input"| RawLog
    RawLog -->|"2. MemoryRecord + ByteSpanPointer"| Encoder
    Encoder -->|"x_t"| SSMCore
    SSMCore -->|"Update h_t & Salience gamma_t"| Sketch
    SSMCore -->|"Write (k_sem, k_ctx) + ByteSpanPointer"| UniIdx
    SSMCore -->|"h_t"| Bridge
    Sketch -->|"Surviving Chunk Refs"| Bridge

    %% Planning Flow (2)
    Bridge -->|"3. CompressedStateBriefing (~600 tokens)"| Planner
    Planner -->|"4. Structured ExecutionPlan"| Orch
    Orch -->|"Dispatch Step k"| Executor

    %% Latent Skill Triggering Flow (3a)
    SSMCore -->|"State Readout z_t"| Router
    UniIdx <-->|"Joint Inner-Product Query"| Router
    Router -->|"5. Unlock ONLY Top-K Tool Schemas"| Executor

    %% On-Demand Exact Retrieval Flow (3b)
    Executor -->|"6a. Query: memory_retrieve(query, anchor_hint)"| SSMCore
    SSMCore -->|"Tri-Modal Score (Sem + State h_t + Anchor)"| UniIdx
    UniIdx -->|"Resolve Exact ByteSpanPointer"| RawLog
    RawLog -->|"Exact Zero-Copy Slice seek/read"| Executor

    %% Tool Execution & Distillation Flow (3c)
    Executor -->|"6b. Invoke Tool(args)"| Router
    Router -->|"Execute"| Tools
    Tools -->|"7. Raw Tool Output O_raw (Verbose)"| Router
    Router -->|"8a. Write Verbatim O_raw"| RawLog
    RawLog -->|"Segmented Records + Pointers"| Encoder
    SSMCore -->|"Gate Salience gamma_j & Surprise delta"| Router
    Router -->|"8b. DistilledToolOutput + Pointer Ref"| Executor
    Router -.->|"High Surprise Spike -> Trigger Re-plan"| Orch
```

### 2.2. Biểu đồ Tuần tự Luồng Thực thi Chi tiết (End-to-End Turn Sequence)

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant O as AgentOrchestrator
    participant M as RawMemoryStore
    participant S as SSMContextEngine
    participant R as SkillRouter
    participant P as LLM Planner
    participant E as LLM Executor
    participant T as External Tool

    U->>O: Gửi yêu cầu (User Prompt)
    O->>M: append(user_prompt, USER_INPUT)
    M-->>O: MemoryRecord (chunk_id, byte_offset, byte_len, anchors)
    O->>S: ingest(record, user_prompt)
    Note over S: Tính x_t, cổng Delta_t, cập nhật h_t, Active Sketch và UnifiedIndex

    O->>S: build_planner_context(user_goal, budget=800)
    S-->>O: CompressedStateBriefing (XML + Pointer Refs)
    O->>P: generate_plan(goal, CompressedStateBriefing)
    P-->>O: ExecutionPlan [Step 1, Step 2, ...]

    loop Cho từng PlanStep k trong ExecutionPlan
        O->>R: select_top_k_skills(step_k.intent, top_k=5)
        R->>S: project_routing_queries(step_k.intent)
        S-->>R: (q_sem, q_ctx_mem, q_ctx_skill) từ h_t
        Note over R: Truy vấn UnifiedIndex + lọc MMR + giữ core tool memory_retrieve
        R-->>O: Top-K Unlocked Skill Schemas

        O->>E: execute_step(step_k, unlocked_schemas)

        alt LLM Executor cần dữ liệu gốc chính xác (On-Demand Retrieval)
            E->>S: retrieve_on_demand(query, anchor_hints)
            Note over S: Kết hợp Semantic + State h_t + Lexical Anchor chọn Top-M ByteSpanPointers
            S->>M: dereference(pointer, verify_checksum=True)
            M-->>S: Exact Raw String (số liệu, tên biến, đường dẫn nguyên bản)
            S-->>E: RetrievedMemoryChunk[]
        end

        E->>R: call_tool(skill_id, args)
        R->>T: Thực thi công cụ
        T-->>R: Raw Output O_raw (VD: 40KB log/JSON)
        R->>M: append_segmented(O_raw, TOOL_OUTPUT)
        M-->>R: Root Pointer + Sub-Chunk Pointers
        R->>S: ingest_batch(sub_chunks)
        S-->>R: Cập nhật h_t + Salience Scores gamma_j + Surprise Score
        Note over R: Extractive Distillation giữ dòng salience cao + gắn [ptr: chk_id @ offset]
        R-->>E: DistilledToolOutput (~250 tokens)

        E-->>O: StepExecutionOutcome

        opt Nếu Surprise Score > tau_replan hoặc Step BLOCKED
            O->>S: build_planner_context(user_goal)
            O->>P: Re-plan dựa trên trạng thái h_t mới nhất
        end
    end

    O-->>U: Kết quả cuối cùng (AgentTurnResult)
```

---

## 3. Giải quyết 3 Nút thắt Kỹ thuật Trọng tâm

### 3.1. Lossy Compression vs. Exact Retrieval: Hippocampal State-to-Offset Pointer (HSOP)

#### Bản chất toán học của vấn đề
Trong mô hình không gian trạng thái chọn lọc (Selective SSM / Mamba), chuỗi đầu vào rời rạc $x_t \in \mathbb{R}^{d_{\text{model}}}$ cập nhật trạng thái ẩn $h_t \in \mathbb{R}^{d_{\text{model}} \times d_{\text{state}}}$ theo phương trình rời rạc hóa phụ thuộc đầu vào:

$$\Delta_t = \text{softplus}(W_\Delta x_t + b_\Delta), \qquad B_t = W_B x_t, \qquad C_t = W_C x_t$$

$$\bar{A}_t = \exp(\Delta_t \odot A), \qquad \bar{B}_t = (\Delta_t \odot A)^{-1}(\exp(\Delta_t \odot A) - I)\cdot (\Delta_t \odot B_t) \approx \Delta_t \odot B_t$$

$$h_t = \bar{A}_t \odot h_{t-1} + \bar{B}_t \odot x_t, \qquad y_t = C_t h_t + D \odot x_t$$

Khai triển đệ quy cho thấy $h_t$ là tổ hợp chồng chập tuyến tính có suy giảm mũ của mọi sự kiện quá khứ:

$$h_t = \sum_{i=1}^{t} \Phi_{t,i} (\bar{B}_i \odot x_i), \quad \text{với } \Phi_{t,i} = \prod_{j=i+1}^{t} \bar{A}_j$$

Do dung lượng cố định $d_{\text{model}} \times d_{\text{state}}$, phép nén $h_t$ bảo toàn xuất sắc **quỹ đạo trạng thái (state trajectory), quan hệ nhân quả và độ nổi bật sự kiện**, nhưng tất yếu là **nén có mất mát (lossy)** đối với ký tự chính xác (ví dụ: đường dẫn `C:\srv\cfg_v3.14_prod.yaml`, mã băm SHA, tên biến `max_retry_backoff_ms`, hoặc số tiền `1,492,038.75`).

#### Cơ chế giải quyết: HSOP (Dual-Key State-to-Offset Indexing + Symbolic Anchor)

Thay vì ép trạng thái $h_t$ phải tự tái tạo văn bản gốc, ta biến $h_t$ thành **Bộ định vị Chỉ mục Hồi hải mã (Stateful Associative Pointer Locator)** trỏ trực tiếp về vùng byte bất biến trên đĩa:

1. **Zero-Copy Binary-Offset Log (`raw_memory.jsonl`):**
   - Mọi bản ghi được tuần tự hóa sang UTF-8 JSON trên một dòng kết thúc bằng `\n` và ghi ở chế độ nhị phân (`ab+`).
   - Tại thời điểm ghi, hệ thống thu được cặp tọa độ vật lý tuyệt đối `(byte_offset, byte_length)` và mã kiểm toàn vẹn `sha256`.
   - Khi giải tham chiếu (dereference), hệ thống thực hiện `file.seek(byte_offset)` và `file.read(byte_length)` trong thời gian $O(1)$, trả về **100% chuỗi gốc từng byte** mà không đi qua bất kỳ mô hình sinh (generative decoder) nào.

2. **Cổng Độ nổi bật Chọn lọc (Selective Write-Salience $\gamma_i$):**
   - Ngay khi sự kiện $i$ đi qua khối SSM, năng lượng ghi vào trạng thái ẩn được đo trực tiếp từ cổng chọn lọc $\Delta_i$:
   $$\gamma_i = \frac{\|\bar{B}_i \odot x_i\|_F}{\|h_i\|_F + \varepsilon} \in (0, 1]$$
   - Sự kiện mang thông tin bước ngoặt (lỗi thực thi, phát hiện cấu hình quan trọng, thay đổi mục tiêu) tạo ra $\Delta_i$ lớn $\Rightarrow \gamma_i$ cao. Nhiễu lặp lại tạo ra $\Delta_i \approx 0 \Rightarrow \gamma_i$ thấp.

3. **Khóa Kép Liên kết Trạng thái (Dual-Key Pointer Entry):**
   Mỗi phân đoạn $i$ sinh ra hai vector khóa chuẩn hóa trên mặt cầu đơn vị $\mathbb{S}^{d_{\text{route}}-1}$:
   - **Content Key ($k_{\text{sem}, i}$):** $k_{\text{sem}, i} = \text{norm}(W_{\text{sem}} x_i)$ — biểu diễn nội dung ngữ nghĩa cục bộ của phân đoạn $i$.
   - **State-Trajectory Key ($k_{\text{ctx}, i}$):** $k_{\text{ctx}, i} = \text{norm}(W_{\text{ctx}} \text{Pool}(h_i))$ — chụp lại **bối cảnh trạng thái tích lũy của Agent tại thời điểm sự kiện $i$ xuất hiện** (đang ở pha nào, sau chuỗi sự kiện gì).

4. **Neo Ký hiệu Chính xác (`AnchorMetadata`):**
   - Bộ trích xuất tất định (Regex + Lexer nhẹ, không tốn LLM) quét phân đoạn gốc lúc ghi để tách các **Symbolic Anchors**: đường dẫn file, định danh biến/hàm (`snake_case`, `camelCase`, `UPPER_CONST`), hằng số số học, URL, mã lỗi (`HTTP 502`, `ECONNREFUSED`, `KeyError`), đưa vào chỉ mục ngược nhẹ (SQLite FTS5 / BM25).

5. **Hàm Điểm Truy xuất Tam hợp (Tri-Modal Pointer Resolution):**
   Khi Executor gửi truy vấn $q$ tại bước hiện tại $t$ (với trạng thái ẩn hiện hành $h_t$), điểm xếp hạng cho con trỏ $i$ là:

   $$S_{\text{mem}}(i \mid q, h_t) = \alpha \underbrace{\langle u_{\text{sem}}(q), k_{\text{sem}, i} \rangle}_{\text{Khớp ngữ nghĩa}} + \beta \underbrace{\langle u_{\text{ctx}}(q, h_t), k_{\text{ctx}, i} \rangle}_{\text{Khớp mạch trạng thái } h_t} + \lambda \underbrace{\text{AnchorBM25}(q, \mathcal{A}_i)}_{\text{Khớp tên biến / số liệu / path}} + \eta \cdot \tilde{\omega}_{i \to t}$$

   trong đó $u_{\text{ctx}}(q, h_t) = \text{norm}(W_h \text{Pool}(h_t) + W_{qh} e(q))$, và $\tilde{\omega}_{i \to t}$ là năng lượng đóng góp còn sống sót của sự kiện $i$ trong $h_t$ (xem Mục 3.2). Top-$M$ con trỏ cao điểm nhất được `dereference()` thẳng từ file gốc trên đĩa.

---

### 3.2. Cầu nối Latent Space (SSM) $\leftrightarrow$ Text Space (LLM)

> **Quyết định Kiến trúc Thực chiến:** Loại bỏ phương án ép tiêm *Soft-Prompt Embeddings* trực tiếp vào tầng đầu vào của LLM trong bản MVP vì: (1) khóa chặt hệ thống khỏi mọi API LLM thương mại cũng như các inference server chuẩn OpenAI (`vLLM`, `Ollama`, `llama.cpp`), và (2) đòi hỏi huấn luyện căn chỉnh (alignment pretraining) hàng chục triệu token giữa không gian ẩn SSM và không gian token của từng dòng LLM cụ thể.

Thay vào đó, ta thiết kế **Cầu nối Hai chiều Thực dụng (`Hybrid Latent-Text Bridge`)** chạy siêu nhẹ trên cả CPU lẫn GPU đơn mà vẫn khai thác trọn vẹn động lực học trạng thái của SSM:

```mermaid
flowchart LR
    subgraph TextToLatent["Chiều 1: Text Space -> SSM Latent Space"]
        RawChunk["Raw Event / Sub-Chunk Text"] --> FrozenEmb["Frozen Mini-Embedder\n(bge-small / e5-small: 384d)"]
        RawChunk --> MetaFeat["Structural Featurizer (32d)\n(event_type, exit_code, anchor_density, len)"]
        FrozenEmb --> Fusion["Linear Norm Projection\nx_t in R^{256}"]
        MetaFeat --> Fusion
        Fusion --> SSM["Event-Level Selective SSM\n(2-4 Layers, d_model=256, d_state=64)"]
    end

    subgraph LatentToText["Chiều 2: SSM Latent Space -> Structured Text Context"]
        SSM --> StateH["Hidden State h_t\n+ Output Readout y_t"]
        StateH --> SketchUpdate["Active State Attribution Sketch\nc_i^{(t)} = A_bar_t * c_i^{(t-1)}"]
        StateH --> MultiReadout["3 Latent Readout Heads\nz_goal, z_state, z_anomaly"]
        SketchUpdate --> Renderer["Deterministic Cognitive Frame Renderer\n(Zero Generative Hallucination)"]
        MultiReadout --> Renderer
        Renderer --> XMLBrief["CompressedStateBriefing\n(XML State Briefing ~500-800 tokens)"]
    end
```

#### Chiều 1: Văn bản $\rightarrow$ Không gian Trạng thái SSM (Event-Level Selective Recurrence)
Thay vì chạy SSM ở mức từng ký tự/BPE token (khiến chuỗi dài hàng trăm nghìn bước và mất ngữ nghĩa nếu backbone nhỏ), SSM hoạt động ở **mức Sự kiện / Phân đoạn Ngữ nghĩa (Event / Micro-Chunk Granularity, ~128–256 tokens/chunk)**:
1. Bộ nhúng tĩnh siêu nhẹ $E_{\text{enc}}$ (đóng băng trọng số, ví dụ `BAAI/bge-small-en-v1.5` hoặc `intfloat/multilingual-e5-small` qua ONNX Runtime, $d_{\text{emb}}=384$) mã hóa văn bản trong ~3–5ms trên CPU.
2. Ghép nối với vector đặc trưng cấu trúc $f_{\text{meta}}(c_t) \in \mathbb{R}^{32}$ (one-hot `EventType`, cờ lỗi, mật độ số liệu/path, độ dài log):
   $$x_t = \text{RMSNorm}\big(W_{\text{in}} [E_{\text{enc}}(c_t) \;\|\; f_{\text{meta}}(c_t)]\big) \in \mathbb{R}^{d_{\text{model}}}$$
3. Đưa $x_t$ qua ngăn xếp **Selective SSM** ($L_{\text{ssm}} = 2\text{–}4$ tầng, $d_{\text{model}}=256, d_{\text{state}}=64$, tổng tham số chỉ ~2.5M). Mỗi bước cập nhật $h_{t-1} \to h_t$ tốn chưa tới **1 millisecond trên CPU**.

#### Chiều 2: Không gian Trạng thái $h_t$ $\rightarrow$ Ngữ cảnh Văn bản Cô đọng cho LLM (Active State Attribution Sketch + Readout)
Làm thế nào để biến tensor liên tục $h_t$ thành văn bản cho `LLM Planner` mà **không sinh ảo giác (zero hallucination)** và **không cần huấn luyện bộ giải mã ngôn ngữ (text decoder)**?

Dựa trên tính chất tuyến tính theo trạng thái của SSM ($h_t = \bar{A}_t \odot h_{t-1} + \bar{B}_t \odot x_t$), ta duy trì một **Phác thảo Quy gán Trạng thái Hoạt động (`Active State Attribution Sketch`)** kích thước tối đa $B$ phần tử (mặc định $B = 48$):
- Khi sự kiện $i$ đi vào ở bước $i$, ta khởi tạo tensor đóng góp $c_i^{(i)} = \bar{B}_i \odot x_i$ (tại tầng cuối của SSM).
- Ở mỗi bước tiếp theo $t > i$, mọi phần tử đang nằm trong Sketch được suy giảm chính xác bằng chính ma trận chuyển trạng thái chọn lọc $\bar{A}_t$ của SSM:
  $$c_i^{(t)} = \bar{A}_t \odot c_i^{(t-1)}, \qquad \omega_{i \to t} = \|c_i^{(t)}\|_F$$
- Nếu $\omega_{i \to t} < \tau_{\text{prune}}$ (hoặc vượt quá $B$ phần tử), phần tử có năng lượng sống sót nhỏ nhất bị loại khỏi Sketch (nhưng vẫn còn nguyên vẹn trong `RawMemoryStore` và `UnifiedStateIndex`!).

Từ $h_t, y_t$ và Sketch, 3 đầu đọc tuyến tính (Readout Heads) trích xuất:
- $z_{\text{goal}} = \text{norm}(W_{\text{goal}} y_t)$: truy xuất mục tiêu & ràng buộc gốc còn hiệu lực.
- $z_{\text{traj}} = \text{norm}(W_{\text{traj}} \text{Pool}(h_t))$: chọn lọc các mốc tiến trình có năng lượng sống sót $\omega_{i \to t}$ lớn nhất trong Sketch.
- $z_{\text{anom}} = \text{norm}(W_{\text{anom}} \text{Pool}(h_t))$: nổi bật hóa các sự kiện có đột biến cổng $\Delta_t$ cao (lỗi chưa giải quyết, thay đổi môi trường).

Bộ `CognitiveFrameRenderer` lắp ghép các trích đoạn ngắn + con trỏ byte thành khối cấu trúc tĩnh (~500–800 tokens) gửi cho `LLM Planner`:

```xml
<ssm_state_briefing step="18" raw_records="342" surprise="0.14">
  <active_goal>[ptr:chk_0001@0..218] Triển khai migration bảng orders mà không khóa ghi bảng users.</active_goal>
  <causal_trajectory>
    <node id="chk_0012" survival="0.89" type="TOOL_OUTPUT">[0..1024] Phát hiện cột legacy_uid có ràng buộc FK tới users(id) tại schema.sql:142.</node>
    <node id="chk_0016" survival="0.94" type="ERROR_EVENT">[4096..4610] Alembic dry-run thất bại: LockNotAvailableError trên idx_orders_uid.</node>
  </causal_trajectory>
  <note>Dữ liệu gốc đầy đủ nằm trong RawMemoryStore; Executor có thể truy xuất chính xác qua memory_retrieve.</note>
</ssm_state_briefing>
```

#### Cơ chế Khởi tạo Chạy ngay (Day-1 Zero-Shot) & Tinh chỉnh Nhẹ (Phase-2 Calibration)
- **Day-1 Zero-Shot (Chạy ngay không cần tập dữ liệu huấn luyện):**
  - Ma trận $A$ khởi tạo chuẩn **S4D-Real / HiPPO** ($A_{d, n} = -(n + 1)$ với $n = 0, \dots, d_{\text{state}}-1$), đảm bảo phổ hằng số thời gian đa thang đo (multi-scale exponential memory).
  - Cổng $\Delta_t$ kết hợp đầu ra tuyến tính với **Độ bất ngờ Ngữ nghĩa (Semantic Surprise Prior)**: $\Delta_t = \text{softplus}\big(W_\Delta x_t + \kappa (1 - \cos(x_t, C_{\text{id}} \bar{h}_{t-1})) + b_{\text{event\_type}}\big)$. Nhờ vậy ngay từ ngày đầu chạy MVP, thông tin mới/lỗi bất thường tự động mở rộng cổng $\Delta_t$, còn log lặp lại tự động đóng cổng $\Delta_t$!
  - Các ma trận chiếu $W_{\text{in}}, W_{\text{sem}}, W_{\text{shared}}$ khởi tạo trực giao bảo toàn tích vô hướng (isometric orthogonal projection) từ không gian nhúng $E_{\text{enc}}$.
- **Phase-2 Contrastive Calibration (Tùy chọn nâng cao):** Huấn luyện ~2.5M tham số của `SSMContextEngine` + `SkillRouter` bằng hàm mục tiêu đối chiếu InfoNCE trên nhật ký `(lịch sử sự kiện, chunk cần lấy, tool được chọn)` trong vài phút trên CPU/1 GPU, giữ nguyên LLM và bộ nhúng đóng băng 100%.

---

### 3.3. Không gian Trạng thái Thống nhất (Unified State Manifold) cho Memory & Tool/Skill

Để SSM định tuyến đồng thời cả **Memory Chunks** lẫn **Tool/Skill Schemas** trong cùng một kiến trúc thay vì duy trì hai hệ thống rời rạc, mọi thực thể có thể định địa chỉ đều được ánh xạ vào **Đa tạp Định tuyến Thống nhất** $\mathcal{U} \subset \mathbb{S}^{d_{\text{route}}-1}$:

1. **Biểu diễn Nút Thống nhất (`UnifiedIndexNode`):**
   Tập đỉnh $\mathcal{V} = \mathcal{V}_{\text{mem}} \cup \mathcal{V}_{\text{skill}}$ dùng chung cấu trúc khóa kép `(k_sem, k_ctx)` kích thước $d_{\text{route}}$:
   - Với $v \in \mathcal{V}_{\text{mem}}$ (`MEMORY_CHUNK`):
     - $k_{\text{sem}}(v) = \text{norm}(W_{\text{sem}} x_{t_v})$ (nội dung sự kiện).
     - $k_{\text{ctx}}(v) = \text{norm}(W_{\text{ctx}}^{\text{mem}} \text{Pool}(h_{t_v}))$ (trạng thái ẩn SSM lúc ghi sự kiện).
   - Với $v \in \mathcal{V}_{\text{skill}}$ (`TOOL_SKILL`):
     - $k_{\text{sem}}(v) = \text{norm}(W_{\text{sem}} x_{\text{card}}(v))$ (nhúng từ *Multi-View Skill Card*: tên hàm + mô tả năng lực + kiểu tham số đầu vào/đầu ra).
     - $k_{\text{ctx}}(v) = \text{norm}(W_{\text{ctx}}^{\text{skill}} x_{\text{precond}}(v))$ (nhúng từ điều kiện tiên quyết *when-to-use / state preconditions*).
     - **Tính dẻo Trực tuyến (Online State-Affinity Plasticity):** Mỗi khi công cụ $v$ được gọi tại trạng thái $h_t$ và thực thi thành công, khóa bối cảnh của nó tự thích nghi nhẹ theo trung bình trượt mũ (EMA):
       $$k_{\text{ctx}}(v) \leftarrow \text{norm}\big((1 - \rho) k_{\text{ctx}}(v) + \rho \, W_{\text{ctx}}^{\text{mem}} \text{Pool}(h_t)\big)$$
       Giúp SSM học dần thói quen "ở trạng thái hệ thống dạng này thì công cụ $v$ phát huy hiệu quả".

2. **Đầu đọc Phân nhánh Có cổng (Bifurcated Mode-Gated Readout):**
   Từ trạng thái ẩn hiện tại $h_t$ và ý định bước thực thi $u_t = E_{\text{enc}}(\text{step\_intent})$, hệ thống tạo trạng thái chung $z_t = \text{RMSNorm}(y_t + W_u u_t)$ rồi chiếu qua hai cổng chế độ vào **cùng một không gian $\mathbb{S}^{d_{\text{route}}-1}$**:

   $$q_t^{(m)} = \text{norm}\Big((W_{\text{shared}} z_t) \odot \sigma(W_{\text{gate}}^{(m)} z_t + b^{(m)})\Big), \qquad m \in \{\text{mem}, \text{skill}\}$$

   Chỉ với **một phép nhân ma trận gộp (Single Batched GEMM)** trên bộ đệm tensor liên tục của `UnifiedStateIndex`, SSM đồng thời:
   - Mở khóa **Top-$K$ Skills** (kết hợp lọc đa dạng **Maximal Marginal Relevance - MMR** và luôn giữ các `is_pinned=True` core skills như `memory_retrieve`) để đưa JSON Schema tinh gọn lên prompt của `LLM Executor`.
   - Sẵn sàng định vị **Top-$M$ Memory Pointers** có cùng mạch trạng thái.

3. **Chưng cất Đầu ra Công cụ qua SSM (`Tool Output Distillation`):**
   Khi công cụ trả về dữ liệu thô $O_{\text{raw}}$:
   - **Bước 1 (Ghi bất biến):** Ghi nguyên bản $O_{\text{raw}}$ vào `RawMemoryStore` (chia thành các `sub_chunks` bảo toàn ranh giới dòng nếu vượt ngưỡng `max_segment_bytes`, mỗi `sub_chunk` có `ByteSpanPointer` riêng).
   - **Bước 2 (Quét qua SSM):** Đẩy tuần tự các `sub_chunks` qua `SSMContextEngine.ingest_batch()`, cập nhật $h_t$, thu được điểm độ nổi bật cổng $\gamma_j$ cho từng đoạn và độ bất ngờ đỉnh `peak_surprise`.
   - **Bước 3 (Trích xuất Tinh gọn Bảo toàn Nguyên bản):** Chọn các phân đoạn tối đa hóa $\gamma_j + \cos(q_{\text{step}}, k_{\text{sem}, j}) + \mathbb{I}[\text{has\_error\_anchor}(s_j)]$ trong ngân sách `token_budget` (mặc định ~300 tokens). Các phần bị lược bỏ được thay bằng nhãn con trỏ chính xác:
     `... [Đã ẩn 84 dòng log trung gian; lưu tại ptr=chk_0049@12840..19200 — gọi memory_retrieve nếu cần chi tiết] ...`
   - **Bước 4 (Cảnh báo Tái lập kế hoạch - Surprise Interrupt):** Nếu `peak_surprise > tau_replan`, gắn cờ `triggered_replan_flag = True` để `AgentOrchestrator` báo cho `LLM Planner` điều chỉnh kế hoạch ngay lập tức.

---

## 4. Đề xuất Tech Stack cho bản MVP

Tech stack dưới đây được tối ưu cho tiêu chí **Gọn nhẹ — Chạy ngay trên máy cá nhân (Windows/macOS/Linux, CPU hoặc 1 GPU phổ thông) — Không vướng lỗi biên dịch CUDA phức tạp**:

| Thành phần | Thư viện / Công nghệ Đề xuất | Lý do Kiến trúc & Phương án Dự phòng Không cần GPU khủng |
| :--- | :--- | :--- |
| **Ngôn ngữ & Runtime** | **Python 3.11+** + **PyTorch >= 2.2** | Hỗ trợ đầy đủ `StrEnum`, `Self`, typing hiện đại và `torch.compile` trên CPU/GPU. |
| **SSM Backbone (2 chế độ qua Protocol)** | **Chế độ mặc định MVP (`PurePyTorchSelectiveSSM`):** Khối Selective S6 / Gated Diagonal SSM tự cài đặt bằng PyTorch thuần (~150 dòng code, chạy ở mức Event/Chunk).<br/>**Chế độ tùy chọn Pretrained (`HFMambaBackbone`):** `transformers.MambaModel` (`state-spaces/mamba-130m-hf`). | Ở mức Event/Chunk ($1\text{–}32$ đoạn mỗi lượt), phép quét đệ quy hoặc Parallel Associative Scan trên PyTorch thuần chạy **< 2ms trên CPU**, tránh hoàn toàn lỗi build wheel `causal-conv1d` / `mamba-ssm` (Triton/CUDA) trên Windows. Đồng thời `transformers >= 4.39` đã tích hợp sẵn PyTorch fallback cho `mamba-130m-hf` chạy mượt không cần GPU. |
| **Frozen Dense Encoder** | **`fastembed`** (ONNX Runtime) hoặc **`sentence-transformers`** với model `BAAI/bge-small-en-v1.5` / `intfloat/multilingual-e5-small` ($384\text{d}$) | Dung lượng ~130MB RAM, hỗ trợ đa ngôn ngữ (Việt + Anh + Code), tốc độ nhúng ~3–5ms/chunk trên CPU nhờ ONNX/AVX2. |
| **Unified Vector & Lexical Index** | **Contiguous `torch.Tensor` (FP32/BF16)** (nâng cấp sang `faiss-cpu` / `usearch` khi $> 10^5$ nodes) + **SQLite FTS5** | Với $< 50,000$ sự kiện mỗi phiên làm việc, phép nhân ma trận `Q @ K.T` trực tiếp trong PyTorch chỉ mất < 1ms và không phát sinh phụ thuộc C++ ngoài. SQLite FTS5 có sẵn trong Python `sqlite3` chuẩn để khớp chính xác Symbolic Anchors. |
| **Raw Memory & Pointer Catalog** | **Binary Append-Only `.jsonl`** + **`sqlite3` (WAL mode)** + **`safetensors`** | Đọc/ghi byte-offset $O(1)$ an toàn đa nền tảng; SQLite WAL đảm bảo tính bền vững ACID cho bảng con trỏ; `safetensors` lưu snapshot trạng thái $h_t$ an toàn, tức thời. |
| **LLM Gateway & Schema Validation** | **`openai` SDK / `litellm`** + **`pydantic >= 2.7`** | Cho phép cắm bất kỳ LLM nào: chạy local qua `Ollama` (`qwen2.5-coder:7b` / `llama3.1:8b`) hoặc gọi API (`Gemini`, `GPT-4o-mini`, `Claude`) với Structured Outputs nghiêm ngặt. |
| **Kiểm thử & Quan sát** | **`pytest`**, **`hypothesis`** (property-based test cho byte-offset), **`structlog`** | Property-based testing đặc biệt hiệu quả để kiểm chứng bất biến không lệch byte với chuỗi Unicode đa byte (tiếng Việt, emoji, log nhị phân). |

---

## 5. Cấu trúc Thư mục Dự án (Directory Tree)

```text
ssm_agent/
├── ARCHITECTURE.md                  # Bản đặc tả kiến trúc kỹ thuật (Tài liệu này)
├── pyproject.toml                   # Cấu hình dependencies, ruff, mypy, pytest
├── configs/
│   ├── default_mvp.yaml             # Siêu tham số SSM (d_model, d_state, top_k, budgets, thresholds)
│   └── logging.yaml                 # Cấu hình telemetry & trace cho trạng thái h_t
├── src/
│   └── ssm_agent/
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── config.py            # Pydantic Settings cho toàn hệ thống
│       │   ├── exceptions.py        # Ngoại lệ chuyên biệt (PointerIntegrityError, SkillNotUnlockedError...)
│       │   ├── protocols.py         # Structural Protocols (SelectiveSSMBackbone, TextEmbedder, LLMClient)
│       │   └── types.py             # Toàn bộ Dataclasses & Pydantic Schemas dùng chung
│       ├── memory/
│       │   ├── __init__.py
│       │   ├── anchor_extractor.py  # Bộ tách Symbolic Anchors tất định (paths, numbers, identifiers, errors)
│       │   ├── raw_store.py         # RawMemoryStore (binary append-only JSONL + SQLite WAL catalog)
│       │   └── segmenter.py         # Chia nhỏ output lớn theo ranh giới dòng/cấu trúc kèm sub-offset chính xác
│       ├── ssm/
│       │   ├── __init__.py
│       │   ├── backbones/
│       │   │   ├── __init__.py
│       │   │   ├── pytorch_s6.py    # Pure-PyTorch Selective SSM (S4D-Real init + Novelty Delta gate)
│       │   │   └── hf_mamba.py      # Adapter cho HuggingFace state-spaces/mamba-130m-hf
│       │   ├── sketch.py            # Active State Attribution Sketch (theo dõi năng lượng sống sót trong h_t)
│       │   ├── unified_index.py     # UnifiedStateIndex cho cả MEMORY_CHUNK và TOOL_SKILL
│       │   └── context_engine.py    # SSMContextEngine (ingest, nén trạng thái, on-demand retrieval)
│       ├── bridge/
│       │   ├── __init__.py
│       │   ├── embedder.py          # Wrapper cho fastembed / sentence-transformers + metadata featurizer
│       │   └── frame_renderer.py    # Chuyển đổi h_t + Active Sketch sang XML CompressedStateBriefing
│       ├── routing/
│       │   ├── __init__.py
│       │   ├── distiller.py         # Salience-guided Tool Output Distillation
│       │   └── skill_router.py      # SkillRouter (Latent Top-K MMR Triggering + Online EMA Plasticity)
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── prompts.py           # System prompts tối giản cho Planner và Executor
│       │   ├── planner.py           # Wrapper gọi LLM Planner từ CompressedStateBriefing
│       │   ├── executor.py          # Wrapper gọi LLM Executor với Unlocked Top-K Tools
│       │   └── orchestrator.py      # AgentOrchestrator điều phối vòng lặp khép kín & Re-plan
│       └── tools/
│           ├── __init__.py
│           ├── builtin_memory.py    # Core pinned skill: memory_retrieve & memory_inspect_window
│           └── sample_skills.py     # Bộ công cụ mẫu (file_ops, python_repl, shell_probe, http_fetch) để test MVP
├── scripts/
│   ├── demo_closed_loop.py          # Kịch bản chạy thử nghiệm vòng lặp khép kín end-to-end
│   └── calibrate_ssm_contrastive.py # Script tùy chọn tinh chỉnh nhẹ ~2.5M tham số bằng InfoNCE
└── tests/
    ├── unit/
    │   ├── test_raw_store_offsets.py
    │   ├── test_selective_ssm_math.py
    │   ├── test_unified_index.py
    │   └── test_skill_router_distill.py
    ├── integration/
    │   ├── test_lossless_pointer_retrieval.py
    │   └── test_closed_loop_orchestrator.py
    └── benchmarks/
        └── bench_context_compression.py
```

---

## 6. Đặc tả Module, Data Contracts & Function Signatures

Coding Agent triển khai các module **phải tuân thủ chính xác** các kiểu dữ liệu, chữ ký hàm (signatures) và hợp đồng hành vi dưới đây.

### 6.1. Core Domain Data Contracts (`core/types.py`)

```python
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, Sequence

import torch
from pydantic import BaseModel, Field


class EventType(StrEnum):
    USER_INPUT = "USER_INPUT"
    PLAN_CREATED = "PLAN_CREATED"
    STEP_THOUGHT = "STEP_THOUGHT"
    TOOL_CALL = "TOOL_CALL"
    TOOL_OUTPUT = "TOOL_OUTPUT"
    ERROR_EVENT = "ERROR_EVENT"
    SYSTEM_NOTE = "SYSTEM_NOTE"


class NodeKind(StrEnum):
    MEMORY_CHUNK = "MEMORY_CHUNK"
    TOOL_SKILL = "TOOL_SKILL"


@dataclass(frozen=True, slots=True)
class ByteSpanPointer:
    """Con trỏ vật lý bất biến trỏ thẳng tới dải byte chính xác trong file nhớ thô."""
    chunk_id: str
    file_path: str
    byte_offset: int          # Vị trí byte bắt đầu tính từ đầu file (0-indexed)
    byte_length: int          # Độ dài chính xác tính theo UTF-8 bytes
    sha256: str               # Mã băm SHA-256 của đúng dải byte payload để kiểm tra toàn vẹn
    parent_chunk_id: str | None = None


@dataclass(frozen=True, slots=True)
class AnchorMetadata:
    """Các neo ký hiệu chính xác được trích xuất tất định lúc ghi."""
    file_paths: tuple[str, ...] = ()
    identifiers: tuple[str, ...] = ()
    numbers: tuple[str, ...] = ()
    error_codes: tuple[str, ...] = ()
    urls: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """Metadata đại diện cho một đơn vị sự kiện đã lưu xuống RawMemoryStore."""
    chunk_id: str
    sequence_num: int
    timestamp_utc: float
    event_type: EventType
    step_id: str | None
    pointer: ByteSpanPointer
    anchors: AnchorMetadata
    token_count: int
    raw_preview: str          # Tối đa 160 ký tự đầu để debug/hiển thị nhanh


@dataclass(slots=True)
class SSMHiddenState:
    """Trạng thái ẩn đệ quy hiện hành của SSMContextEngine."""
    step: int
    # Tensor trạng thái chính có shape: [num_layers, d_model, d_state]
    layer_states: torch.Tensor
    # Bản đồ chunk_id -> tensor đóng góp còn sống sót [d_model, d_state] ở tầng cuối
    active_sketch: dict[str, torch.Tensor] = field(default_factory=dict)
    last_salience: float = 0.0
    last_surprise_score: float = 0.0


@dataclass(frozen=True, slots=True)
class CompressedStateBriefing:
    """Ngữ cảnh siêu cô đọng xuất từ không gian ẩn SSM gửi cho LLM Planner."""
    step: int
    total_raw_records: int
    active_goal_digest: str
    causal_trajectory_lines: tuple[str, ...]
    salient_anomalies: tuple[str, ...]
    referenced_pointers: tuple[ByteSpanPointer, ...]
    surprise_score: float
    rendered_xml: str         # Chuỗi XML hoàn chỉnh đưa trực tiếp vào prompt của Planner
    token_estimate: int


@dataclass(frozen=True, slots=True)
class RetrievedMemoryChunk:
    """Kết quả giải tham chiếu chính xác từ RawMemoryStore thông qua SSM."""
    record: MemoryRecord
    exact_content: str        # Chuỗi gốc từng byte đọc từ đĩa, tuyệt đối không qua LLM tóm tắt
    total_score: float
    semantic_score: float
    state_trajectory_score: float
    anchor_lexical_score: float
    verified_integrity: bool


@dataclass(frozen=True, slots=True)
class SkillDescriptor:
    """Đặc tả một công cụ/kỹ năng đăng ký vào không gian trạng thái thống nhất."""
    skill_id: str
    name: str
    description: str
    when_to_use: str
    preconditions: tuple[str, ...]
    parameters_json_schema: dict[str, Any]
    safety_tier: Literal["READ_ONLY", "WORKSPACE_WRITE", "EXTERNAL_SIDE_EFFECT"] = "READ_ONLY"
    is_pinned: bool = False   # Nếu True (VD: memory_retrieve), luôn được mở khóa cho Executor
    schema_token_cost: int = 0


@dataclass(frozen=True, slots=True)
class RoutedSkill:
    """Kỹ năng được SSM mở khóa cho bước thực thi hiện tại."""
    descriptor: SkillDescriptor
    total_routing_score: float
    state_affinity_score: float
    intent_similarity_score: float


@dataclass(frozen=True, slots=True)
class DistilledToolOutput:
    """Đầu ra công cụ sau khi đã ghi vào RawMemoryStore, cập nhật h_t và chưng cất."""
    skill_id: str
    root_pointer: ByteSpanPointer
    sub_pointers: tuple[ByteSpanPointer, ...]
    distilled_text: str       # Bản trích xuất tinh gọn giữ nguyên số liệu gốc + gắn nhãn con trỏ
    raw_byte_length: int
    distilled_token_count: int
    peak_salience: float
    peak_surprise: float
    triggered_replan_flag: bool


@dataclass(slots=True)
class UnifiedIndexNode:
    """Đỉnh biểu diễn chung cho cả MEMORY_CHUNK và TOOL_SKILL trên S^{d_route - 1}."""
    node_id: str              # Định dạng "mem:<chunk_id>" hoặc "skill:<skill_id>"
    node_kind: NodeKind
    semantic_key: torch.Tensor        # Shape: [d_route], L2-normalized
    state_affinity_key: torch.Tensor  # Shape: [d_route], L2-normalized
    salience: float
    created_step: int
    target_id: str            # chunk_id hoặc skill_id


class PlanStep(BaseModel):
    """Một bước trong kế hoạch hành động do LLM Planner sinh ra."""
    step_id: str = Field(description="Mã định danh bước, VD: step_1")
    intent: str = Field(description="Mục tiêu cụ thể của bước này để định tuyến Skill & Memory")
    expected_outcome: str = Field(description="Tiêu chí hoàn thành bước")
    anchor_hints: list[str] = Field(default_factory=list, description="Tên biến, file hoặc mã lỗi cần chú ý")


class ExecutionPlan(BaseModel):
    """Kế hoạch tổng thể do LLM Planner tạo ra từ CompressedStateBriefing."""
    plan_id: str
    rationale_summary: str
    steps: list[PlanStep]


@dataclass(frozen=True, slots=True)
class StepExecutionOutcome:
    """Kết quả thực thi một PlanStep bởi LLM Executor."""
    step_id: str
    status: Literal["COMPLETED", "BLOCKED", "NEEDS_REPLAN"]
    executor_summary: str
    invoked_skills: tuple[str, ...]
    produced_pointers: tuple[ByteSpanPointer, ...]
    max_surprise_observed: float


@dataclass(frozen=True, slots=True)
class AgentTurnResult:
    """Kết quả hoàn chỉnh của một lượt tương tác khép kín."""
    final_response: str
    executed_plans: tuple[ExecutionPlan, ...]
    step_outcomes: tuple[StepExecutionOutcome, ...]
    final_ssm_step: int
    replan_count: int
```

### 6.2. Core Protocols (`core/protocols.py`)

```python
class TextEmbedder(Protocol):
    @property
    def embedding_dim(self) -> int: ...

    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        """Trả về tensor float32 L2-normalized có shape [len(texts), embedding_dim]."""
        ...


class SelectiveSSMBackbone(Protocol):
    @property
    def d_model(self) -> int: ...

    @property
    def d_state(self) -> int: ...

    @property
    def num_layers(self) -> int: ...

    def init_state(self) -> torch.Tensor:
        """Khởi tạo trạng thái rỗng shape [num_layers, d_model, d_state]."""
        ...

    def step(
        self,
        x_t: torch.Tensor,
        prev_layer_states: torch.Tensor,
        novelty_prior: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Thực thi 1 bước đệ quy O(1) cho vector sự kiện x_t shape [d_model].
        Returns:
            y_t: Vector đầu ra tầng cuối shape [d_model]
            next_layer_states: Trạng thái mới shape [num_layers, d_model, d_state]
            last_a_bar: Hệ số suy giảm tầng cuối shape [d_model, d_state] (dùng cập nhật Active Sketch)
            last_write_term: Hạng tử ghi B_bar_t * x_t tầng cuối shape [d_model, d_state]
        """
        ...


ToolCallable = Callable[[dict[str, Any]], str | dict[str, Any]]
```

---

### 6.3. `RawMemoryStore` (`memory/raw_store.py`)

```python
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
        """Khởi tạo thư mục lưu trữ, mở file log ở chế độ nhị phân và khởi tạo bảng SQLite + FTS5."""
        ...

    def append(
        self,
        content: str,
        event_type: EventType,
        step_id: str | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        """
        Tuần tự hóa bản ghi sang UTF-8 bytes (kết thúc bằng '\\n'), ghi vào cuối file log,
        trích xuất AnchorMetadata, lưu vào SQLite Catalog + FTS5 và trả về MemoryRecord.
        """
        ...

    def append_segmented(
        self,
        content: str,
        event_type: EventType,
        step_id: str | None = None,
        max_segment_bytes: int = 2048,
        overlap_lines: int = 2,
    ) -> tuple[MemoryRecord, list[MemoryRecord]]:
        """
        Dành cho đầu ra công cụ lớn: ghi toàn bộ bản gốc làm root record (hoặc chuỗi dòng liên tiếp)
        và tính toán danh sách sub-records có ByteSpanPointer trỏ chính xác vào từng phân đoạn con
        mà KHÔNG nhân đôi dữ liệu lưu trữ trên đĩa.
        """
        ...

    def dereference(
        self,
        pointer: ByteSpanPointer,
        verify_checksum: bool = True,
    ) -> str:
        """
        Thực hiện seek(pointer.byte_offset) và read(pointer.byte_length) ở chế độ nhị phân ('rb').
        Kiểm tra SHA-256 nếu verify_checksum=True (ném PointerIntegrityError nếu sai lệch).
        Trả về đúng chuỗi raw payload gốc.
        """
        ...

    def dereference_window(
        self,
        chunk_id: str,
        before: int = 1,
        after: int = 1,
    ) -> list[tuple[MemoryRecord, str]]:
        """Đọc mở rộng các bản ghi liền kề theo sequence_num khi Executor cần ngữ cảnh lân cận."""
        ...

    def search_anchors(
        self,
        query: str,
        anchor_hints: Sequence[str] | None = None,
        limit: int = 32,
    ) -> dict[str, float]:
        """
        Truy vấn chỉ mục ngược SQLite FTS5 trên các Symbolic Anchors (tên biến, path, số liệu, lỗi).
        Trả về map {chunk_id: normalized_bm25_score}.
        """
        ...

    def get_record(self, chunk_id: str) -> MemoryRecord | None:
        """Tra cứu nhanh MemoryRecord từ SQLite Catalog theo chunk_id."""
        ...

    def close(self) -> None:
        """Đóng an toàn kết nối SQLite và file descriptor."""
        ...
```

---

### 6.4. `UnifiedStateIndex` (`ssm/unified_index.py`)

```python
class UnifiedStateIndex:
    """
    Chỉ mục Đa tạp Không gian Trạng thái Thống nhất S^{d_route - 1}
    quản lý chung cả MEMORY_CHUNK và TOOL_SKILL.
    """

    def __init__(self, d_route: int = 256, device: str = "cpu") -> None: ...

    def upsert_node(self, node: UnifiedIndexNode) -> int:
        """Thêm mới hoặc cập nhật một UnifiedIndexNode vào bộ đệm tensor liên tục."""
        ...

    def query(
        self,
        q_sem: torch.Tensor,
        q_ctx: torch.Tensor,
        node_kind: NodeKind | None = None,
        top_k: int = 10,
        alpha_sem: float = 0.55,
        beta_ctx: float = 0.45,
    ) -> list[tuple[UnifiedIndexNode, float, float]]:
        """
        Thực thi phép nhân ma trận gộp tính điểm kết hợp giữa Semantic Key và State-Affinity Key.
        Returns: Danh sách (node, semantic_score, state_affinity_score) sắp giảm dần.
        """
        ...

    def update_skill_affinity_ema(
        self,
        skill_id: str,
        projected_state_vec: torch.Tensor,
        ema_rate: float = 0.05,
    ) -> None:
        """Cập nhật trực tuyến vector state_affinity_key của công cụ khi thực thi thành công."""
        ...

    def get_skill_semantic_matrix(self, skill_ids: Sequence[str]) -> torch.Tensor:
        """Lấy ma trận vector ngữ nghĩa [K, d_route] phục vụ tính đa dạng MMR trong SkillRouter."""
        ...

    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> UnifiedStateIndex: ...
```

---

### 6.5. `SSMContextEngine` (`ssm/context_engine.py`)

```python
class SSMContextEngine:
    """
    Trái tim điều phối trạng thái ẩn h_t:
    - Đọc sự kiện mới, tính cổng chọn lọc Delta_t và cập nhật h_t trong O(1).
    - Duy trì Active State Attribution Sketch.
    - Nén trạng thái thành CompressedStateBriefing cho Planner.
    - Giải quyết truy xuất On-Demand chính xác từ RawMemoryStore cho Executor.
    """

    def __init__(
        self,
        raw_store: RawMemoryStore,
        unified_index: UnifiedStateIndex,
        backbone: SelectiveSSMBackbone,
        embedder: TextEmbedder,
        d_route: int = 256,
        max_sketch_entries: int = 48,
        sketch_prune_threshold: float = 1e-3,
    ) -> None: ...

    def ingest(
        self,
        record: MemoryRecord,
        raw_text: str,
    ) -> tuple[SSMHiddenState, float, float]:
        """
        Mã hóa sự kiện sang x_t, chạy 1 bước Selective SSM cập nhật h_t,
        cập nhật Active Sketch bằng ma trận suy giảm A_bar_t, và ghi con trỏ kép vào UnifiedStateIndex.
        Returns: (updated_state, salience_gamma, surprise_score)
        """
        ...

    def ingest_batch(
        self,
        items: Sequence[tuple[MemoryRecord, str]],
    ) -> tuple[SSMHiddenState, list[float], float]:
        """
        Đẩy tuần tự một lô phân đoạn (VD: các sub-chunks của đầu ra công cụ) qua SSM.
        Returns: (updated_state, per_chunk_salience_list, peak_surprise_score)
        """
        ...

    def build_planner_context(
        self,
        active_user_goal: str,
        token_budget: int = 800,
    ) -> CompressedStateBriefing:
        """
        Chiếu trạng thái ẩn h_t qua 3 đầu đọc (goal, trajectory, anomaly) kết hợp Active Sketch
        để kết xuất bản tóm tắt trạng thái có gắn con trỏ (<ssm_state_briefing>) dưới ngưỡng token_budget.
        """
        ...

    def retrieve_on_demand(
        self,
        query: str,
        anchor_hints: Sequence[str] | None = None,
        top_k: int = 5,
        max_total_tokens: int = 1200,
    ) -> list[RetrievedMemoryChunk]:
        """
        Thực thi phương trình Tri-Modal Pointer Resolution (Semantic + State Trajectory h_t + Symbolic Anchor),
        sau đó gọi raw_store.dereference() để trả về dữ liệu gốc chính xác tuyệt đối cho LLM Executor.
        """
        ...

    def project_routing_queries(
        self,
        intent_text: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Thực hiện Bifurcated Mode-Gated Readout từ trạng thái h_t hiện tại.
        Returns: (q_sem, q_ctx_mem, q_ctx_skill), mỗi vector có shape [d_route] chuẩn hóa L2.
        """
        ...

    def project_current_state_key(self) -> torch.Tensor:
        """Xuất vector trạng thái chuẩn hóa [d_route] từ h_t để cập nhật EMA hoặc ghi khóa k_ctx."""
        ...

    def get_state(self) -> SSMHiddenState: ...

    def save_checkpoint(self, checkpoint_path: Path) -> None:
        """Lưu trạng thái h_t và trọng số các đầu đọc ra định dạng safetensors."""
        ...

    def load_checkpoint(self, checkpoint_path: Path) -> None: ...
```

---

### 6.6. `SkillRouter` (`routing/skill_router.py`)

```python
class SkillRouter:
    """
    Điều phối Công cụ & Kỹ năng qua trung gian SSM:
    1. Latent Skill Triggering: Chỉ mở khóa Top-K công cụ phù hợp nhất với trạng thái h_t + intent.
    2. Tool Output Distillation: Ghi output thô vào RawMemoryStore, cập nhật h_t, trả về bản tinh gọn.
    """

    def __init__(
        self,
        ssm_engine: SSMContextEngine,
        raw_store: RawMemoryStore,
        unified_index: UnifiedStateIndex,
        embedder: TextEmbedder,
        replan_surprise_threshold: float = 0.78,
    ) -> None: ...

    def register_skill(
        self,
        descriptor: SkillDescriptor,
        handler: ToolCallable,
    ) -> None:
        """
        Mã hóa Multi-View Skill Card (semantic_key) và Preconditions (state_affinity_key),
        đưa vào UnifiedStateIndex với node_kind=TOOL_SKILL và lưu handler thực thi.
        """
        ...

    def list_capability_domains(self) -> list[str]:
        """
        Trả về danh sách nhãn năng lực mức cao cực gọn (~50 tokens tổng, KHÔNG kèm JSON schema)
        để LLM Planner biết hệ thống có nhóm khả năng nào khi lập kế hoạch.
        """
        ...

    def select_top_k_skills(
        self,
        step_intent: str,
        top_k: int = 5,
        mmr_lambda: float = 0.70,
    ) -> list[RoutedSkill]:
        """
        Dựa trên vector (q_sem, q_ctx_skill) chiếu từ SSMContextEngine, truy vấn UnifiedStateIndex,
        áp dụng Maximal Marginal Relevance (MMR) để tránh trùng lặp công cụ và luôn gộp các skill
        có is_pinned=True (như memory_retrieve).
        """
        ...

    def format_tool_schemas_for_executor(
        self,
        routed_skills: Sequence[RoutedSkill],
    ) -> list[dict[str, Any]]:
        """Chuyển đổi danh sách RoutedSkill đã mở khóa sang chuẩn OpenAI Function/Tool Calling JSON."""
        ...

    def execute_and_distill(
        self,
        skill_id: str,
        arguments: dict[str, Any],
        step_id: str,
        step_goal: str,
        unlocked_skill_ids: set[str],
        distill_token_budget: int = 350,
    ) -> DistilledToolOutput:
        """
        1. Kiểm tra quyền: ném SkillNotUnlockedError nếu skill_id không nằm trong unlocked_skill_ids.
        2. Thực thi handler(arguments) thu kết quả thô O_raw (bắt ngoại lệ thành ERROR_EVENT nếu lỗi).
        3. Ghi nguyên bản O_raw vào RawMemoryStore qua append_segmented().
        4. Đẩy các phân đoạn qua ssm_engine.ingest_batch() -> cập nhật h_t, lấy salience gamma_j & surprise.
        5. Nếu thành công, gọi unified_index.update_skill_affinity_ema().
        6. Chưng cất trích xuất các dòng có điểm salience + relevance cao nhất kèm nhãn [ptr: chunk_id @ offset].
        """
        ...
```

---

### 6.7. `AgentOrchestrator` (`agents/orchestrator.py`)

```python
class AgentOrchestrator:
    """
    Bộ điều phối vòng lặp nhận thức khép kín kết nối User <-> SSM <-> Planner <-> Executor <-> Tools.
    """

    def __init__(
        self,
        raw_store: RawMemoryStore,
        ssm_engine: SSMContextEngine,
        skill_router: SkillRouter,
        planner_llm: Any,     # Tuân thủ LLMClient protocol
        executor_llm: Any,    # Tuân thủ LLMClient protocol
        max_replans_per_turn: int = 3,
        max_tool_calls_per_step: int = 6,
        planner_token_budget: int = 800,
    ) -> None: ...

    def run_turn(self, user_input: str) -> AgentTurnResult:
        """
        Thực thi trọn vẹn 1 lượt yêu cầu của người dùng:
        1. Lưu user_input vào RawMemoryStore -> cập nhật h_t qua SSMContextEngine.
        2. Xuất CompressedStateBriefing -> gọi generate_plan().
        3. Duyệt từng PlanStep -> gọi execute_step().
        4. Kiểm tra should_replan() sau mỗi bước; nếu True và chưa vượt max_replans_per_turn,
           lấy CompressedStateBriefing mới từ h_t và tái lập kế hoạch cho phần việc còn lại.
        5. Tổng hợp câu trả lời cuối cùng và ghi nhận vào RawMemoryStore + SSM.
        """
        ...

    def generate_plan(
        self,
        user_goal: str,
        briefing: CompressedStateBriefing,
    ) -> ExecutionPlan:
        """Gọi LLM Planner chỉ với CompressedStateBriefing + danh sách capability domains mức cao."""
        ...

    def execute_step(
        self,
        step: PlanStep,
        plan_context_header: str,
    ) -> StepExecutionOutcome:
        """
        Mở khóa Top-K skills qua SkillRouter, khởi chạy vòng lặp ReAct cục bộ của LLM Executor
        (chỉ trong phạm vi bước hiện tại với các quan sát đã chưng cất và truy xuất on-demand).
        """
        ...

    def should_replan(
        self,
        outcome: StepExecutionOutcome,
        current_state: SSMHiddenState,
    ) -> bool:
        """Trả về True nếu outcome.status in ('BLOCKED', 'NEEDS_REPLAN') hoặc surprise vượt ngưỡng."""
        ...
```

---

## 7. Các Bất biến Hệ thống & Ràng buộc Kỹ thuật (System Invariants)

Coding Agent khi cài đặt từng module **bắt buộc đảm bảo 5 bất biến sau**:

1. **Bất biến Nhị phân Đa nền tảng (Binary Byte-Offset Invariant — Đặc biệt quan trọng trên Windows):**
   - File `raw_memory.jsonl` **luôn luôn** phải mở ở chế độ nhị phân (`"ab"` khi ghi, `"rb"` khi đọc), tuyệt đối không mở ở chế độ text mặc định của Windows để tránh Python tự động dịch `\n` $\leftrightarrow$ `\r\n` làm lệch `byte_offset` và hỏng mã băm `sha256`.
   - Mọi phép tính `byte_offset` và `byte_length` tính trên mảng `bytes` sau khi đã `.encode("utf-8")`, không tính bằng `len(str)` vì ký tự tiếng Việt và Unicode chiếm 2–4 bytes/ký tự.
2. **Bất biến Cô lập Ngữ cảnh LLM (Strict Context Isolation Invariant):**
   - `LLM Planner` không bao giờ nhận danh sách JSON Schema đầy đủ của các tools và không bao giờ nhận nội dung thô từ `RawMemoryStore`.
   - `LLM Executor` chỉ nhận JSON Schema của `Top-K` skills đã được `SkillRouter` mở khóa (cộng các skill `is_pinned=True`). Mọi lệnh gọi tới skill chưa mở khóa phải bị chặn ở tầng `SkillRouter` bằng `SkillNotUnlockedError`.
3. **Bất biến Không Biến dạng Dữ liệu Gốc (Zero-Paraphrase Retrieval Invariant):**
   - Trong cả hai luồng `retrieve_on_demand()` và `execute_and_distill()`, các đoạn văn bản trích lên từ `RawMemoryStore` phải là **lát cắt nguyên bản (verbatim slices)** kèm nhãn `[ptr: chunk_id @ start..end]`, tuyệt đối không dùng một mô hình sinh văn bản khác để viết lại làm sai lệch số liệu hay tên biến.
4. **Bất biến Thời gian Hằng số Trạng thái (Constant-Complexity State Update Invariant):**
   - Hàm `SSMContextEngine.ingest()` không được quét lại toàn bộ lịch sử sự kiện cũ. Chi phí tính toán mỗi bước phải chỉ phụ thuộc vào kích thước cố định $(d_{\text{model}}, d_{\text{state}}, B_{\text{sketch}})$.
5. **Bất biến Luôn có Lối thoát Truy xuất (Pinned Escape-Hatch Invariant):**
   - Công cụ nội tại `memory_retrieve(query, anchor_hints)` phải luôn có `is_pinned = True` để dù `SkillRouter` lọc gắt đến đâu, `LLM Executor` vẫn luôn có khả năng tra cứu ngược dữ liệu đã bị chưng cất.

---

## 8. Lộ trình Triển khai & Tiêu chí Kiểm thử (Implementation Roadmap)

Lộ trình được chia thành **5 Pha độc lập, tuần tự**, mỗi pha có đầu ra rõ ràng và bộ kiểm thử tự động (`pytest`) làm điều kiện nghiệm thu trước khi chuyển sang pha kế tiếp.

### Phase 1: Nền tảng Lưu trữ Bất biến & Con trỏ Vật lý (`core` + `memory`)
- **Phạm vi triển khai:**
  - `src/ssm_agent/core/{types.py, exceptions.py, config.py, protocols.py}`
  - `src/ssm_agent/memory/{anchor_extractor.py, segmenter.py, raw_store.py}`
- **Tiêu chí kiểm thử (`tests/unit/test_raw_store_offsets.py`):**
  - **TC-1.1 (Unicode & Windows Binary Offset):** Ghi 1,000 bản ghi hỗn hợp gồm tiếng Việt có dấu, emoji, đường dẫn Windows (`C:\Users\dev\config_v2.yaml`), JSON lồng nhau và số thực độ chính xác cao (`0.00004819273`). Gọi `dereference()` ngẫu nhiên 200 con trỏ $\rightarrow$ khớp `exact_content == original_content` 100% và `verified_integrity == True`.
  - **TC-1.2 (Tamper Detection):** Cố tình sửa 1 byte trên đĩa trong `raw_memory.jsonl` $\rightarrow$ `dereference(..., verify_checksum=True)` bắt buộc ném `PointerIntegrityError`.
  - **TC-1.3 (Segmented Sub-Pointers):** Đẩy một chuỗi log dài 50KB qua `append_segmented()` $\rightarrow$ từng `sub_pointer` khi `dereference()` trả về đúng lát cắt con không mất dòng và tổng dung lượng đĩa không bị nhân đôi.
  - **TC-1.4 (Symbolic Anchor Search):** Truy vấn `search_anchors("ECONNREFUSED port 5432 cfg_prod.toml")` trả về đúng `chunk_id` chứa mã lỗi và tên file tương ứng ở vị trí Top-1.

### Phase 2: Hạt nhân Selective SSM, Active Sketch & Unified Index (`ssm` + `bridge`)
- **Phạm vi triển khai:**
  - `src/ssm_agent/bridge/{embedder.py, frame_renderer.py}`
  - `src/ssm_agent/ssm/backbones/pytorch_s6.py` (và tùy chọn `hf_mamba.py`)
  - `src/ssm_agent/ssm/{sketch.py, unified_index.py, context_engine.py}`
- **Tiêu chí kiểm thử (`tests/unit/test_selective_ssm_math.py` & `test_unified_index.py`):**
  - **TC-2.1 ($O(1)$ Recurrence Latency & Shape Stability):** Chạy `ingest()` liên tiếp 2,000 sự kiện trên CPU $\rightarrow$ thời gian trung bình của bước thứ 2,000 không vượt quá $1.5\times$ bước thứ 10 (chứng minh không suy thoái bậc hai), không xuất hiện `NaN`/`Inf` trong `layer_states`.
  - **TC-2.2 (Selective Gate Salience):** Đưa vào 20 bản ghi log heartbeat giống hệt nhau nối tiếp bởi 1 bản ghi `ERROR_EVENT` mới lạ $\rightarrow$ điểm `salience_gamma` và `surprise_score` của bản ghi lỗi cao hơn trung bình nhóm heartbeat tối thiểu $2.0\times$.
  - **TC-2.3 (Bounded Planner Context):** Sau khi nạp 500KB lịch sử vào hệ thống, `build_planner_context(token_budget=800)` luôn xuất ra `CompressedStateBriefing` hợp lệ có số token $\le 800$ và chứa các nhãn `[ptr: chk_...]` hợp lệ.
  - **TC-2.4 (Checkpoint Determinism):** Lưu trạng thái bằng `save_checkpoint()`, tạo instance mới gọi `load_checkpoint()` rồi nạp thêm cùng một sự kiện $\rightarrow$ sai số chuẩn $\ell_\infty$ giữa hai `layer_states` $< 10^{-6}$.

### Phase 3: Truy xuất On-Demand Không Mất mát & Điều phối Skill qua SSM (`routing` + `tools`)
- **Phạm vi triển khai:**
  - `src/ssm_agent/routing/{distiller.py, skill_router.py}`
  - `src/ssm_agent/tools/{builtin_memory.py, sample_skills.py}`
- **Tiêu chí kiểm thử (`tests/unit/test_skill_router_distill.py` & `tests/integration/test_lossless_pointer_retrieval.py`):**
  - **TC-3.1 (Needle-in-a-Stateful-Haystack Exactness):** Cài một chuỗi khóa bí mật / số liệu `API_TIMEOUT_MS = 17389` và đường dẫn `/opt/srv/shard_09/db.conf` ở sự kiện thứ 15 trong tổng số 500 sự kiện nhiễu. Khi truy vấn qua `retrieve_on_demand()`, kết quả trả về giữ nguyên chính xác từng ký tự `17389` và `/opt/srv/shard_09/db.conf`.
  - **TC-3.2 (Latent Top-K Skill Filtering):** Đăng ký 30 công cụ thuộc 6 miền khác nhau (SQL, Git, FileSystem, HTTP, Docker, Math). Khi trạng thái $h_t$ mang thông tin lỗi migration SQL và `top_k=4`, `select_top_k_skills()` mở khóa đúng nhóm công cụ SQL + `memory_retrieve` (pinned), giảm > 80% lượng token JSON Schema so với gửi cả 30 công cụ.
  - **TC-3.3 (Unauthorized Tool Guard):** Gọi `execute_and_distill()` với một `skill_id` không nằm trong tập `unlocked_skill_ids` $\rightarrow$ ném `SkillNotUnlockedError`.
  - **TC-3.4 (Verbose Output Distillation):** Công cụ trả về 30KB stack trace kèm 1 dòng `ZeroDivisionError at pipeline.py:219` ở cuối $\rightarrow$ `DistilledToolOutput` nén xuống $\le 350$ tokens, giữ nguyên dòng lỗi `pipeline.py:219` và đính kèm `root_pointer` hợp lệ vào `RawMemoryStore`.

### Phase 4: Bộ Điều phối Khép kín Planner – Executor & Adaptive Re-planning (`agents`)
- **Phạm vi triển khai:**
  - `src/ssm_agent/agents/{prompts.py, planner.py, executor.py, orchestrator.py}`
  - `scripts/demo_closed_loop.py`
- **Tiêu chí kiểm thử (`tests/integration/test_closed_loop_orchestrator.py`):**
  - **TC-4.1 (Mocked LLM Closed-Loop):** Kiểm thử end-to-end với Mock LLM xác nhận: `Planner` chỉ nhận `CompressedStateBriefing`; `Executor` gọi `sample_skill` nhận `DistilledToolOutput`, sau đó gọi `memory_retrieve` lấy dữ liệu chi tiết gốc từ `RawMemoryStore` và hoàn thành kế hoạch.
  - **TC-4.2 (Surprise-Triggered Re-plan):** Giả lập bước 2 trong kế hoạch 4 bước gặp lỗi môi trường bất ngờ làm `peak_surprise > replan_surprise_threshold` $\rightarrow$ `AgentOrchestrator` tự động ngắt kế hoạch cũ, sinh `CompressedStateBriefing` mới từ $h_t$ và gọi `LLM Planner` lập kế hoạch thay thế (`replan_count == 1`).

### Phase 5: Benchmark Hiệu năng & Tinh chỉnh Đối chiếu Nhẹ (`benchmarks` + `scripts`)
- **Phạm vi triển khai:**
  - `tests/benchmarks/bench_context_compression.py`
  - `scripts/calibrate_ssm_contrastive.py`
- **Tiêu chí nghiệm thu hệ thống:**
  - **BM-5.1 (Token Compression Ratio):** Trên phiên tác vụ dài 50 bước công cụ (tổng log thô > 120,000 tokens), tổng token prompt trung bình mỗi lượt gọi LLM giảm **$\ge 85\%$** so với baseline nhồi ngữ cảnh, trong khi độ chính xác trích xuất số liệu/đường dẫn đạt **100%** trên các truy vấn đã giải tham chiếu.
  - **BM-5.2 (Contrastive Calibration Uplift):** Sau khi chạy script tinh chỉnh InfoNCE trên tập mẫu 500 quỹ đạo tổng hợp (< 10 phút trên máy cá nhân), chỉ số `Recall@5` của cả `SkillRouter` và `retrieve_on_demand` tăng có ý nghĩa thống kê so với khởi tạo Zero-Shot ban đầu.
