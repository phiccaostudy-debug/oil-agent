# SSM-Mediated Cognitive Agent (SMCA)

An architecture and Python/PyTorch implementation for an **SSM-Mediated Cognitive Agent** that decouples immutable raw memory from LLM reasoning via a **Selective State Space Model (SSM)** mediation layer.

> Full architectural specification, mathematical formulation, and module contracts: [`ARCHITECTURE.md`](ARCHITECTURE.md)

---

## Core Architecture

```
User Input / Tools ──▶ RawMemoryStore (Binary Append-Only JSONL + SQLite WAL/FTS5)
                            │
                            ▼  O(1) State Update & Dual-Key Indexing
                     SSMContextEngine (Pure-PyTorch Selective S6 + Active Sketch)
                       ├──▶ CompressedStateBriefing (<ssm_state_briefing>) ──▶ LLM Planner
                       ├──▶ SkillRouter (Top-K MMR + Tool Output Distillation) ──▶ LLM Executor
                       └──▶ HSOP On-Demand Exact Retrieval (seek/read bytes) ◀── memory_retrieve
```

### Key Mechanisms
1. **Lossless State-to-Offset Indexing (HSOP):** `RawMemoryStore` stores 100% verbatim UTF-8 payloads in binary append-only `raw_memory.jsonl` with exact `(byte_offset, byte_length, sha256)` pointers and SQLite FTS5 symbolic anchors (`AnchorMetadata`). Retrieval dereferences directly from disk with zero paraphrasing.
2. **Event-Level Selective SSM (`PurePyTorchSelectiveSSM`):** Maintains an $O(1)$ recurrent hidden state $h_t$ with S4D-Real/HiPPO initialization, novelty-gated $\Delta_t$, and an `ActiveStateSketch` that tracks surviving event contributions without requiring CUDA compilation.
3. **Unified State Manifold (`UnifiedStateIndex`) & `SkillRouter`:** Indexes both `MEMORY_CHUNK` and `TOOL_SKILL` nodes on $\mathbb{S}^{d_{\text{route}}-1}$, unlocks only the Top-$K$ relevant tool schemas (always keeping `memory_retrieve` pinned), and distills verbose tool outputs back into bounded verbatim pointer slices.
4. **Adaptive Surprise-Triggered Re-planning (`AgentOrchestrator`):** Enforces strict context isolation between `PlannerAgent` and `ExecutorAgent`, automatically triggering re-planning when tool execution produces a surprise spike exceeding the threshold.

---

## Project Structure

```text
ssm_agent/
├── ARCHITECTURE.md                  # Full technical specification & module contracts
├── pyproject.toml                   # Package config, dependencies, pytest settings
├── configs/
│   ├── default_mvp.yaml             # SSM, embedder, memory, routing, orchestrator defaults
│   └── logging.yaml
├── src/ssm_agent/
│   ├── core/                        # Types, Pydantic configs, protocols, exceptions
│   ├── memory/                      # RawMemoryStore, UTF-8 byte segmenter, anchor extractor
│   ├── ssm/                         # PurePyTorchSelectiveSSM, HFMambaBackbone, Sketch, UnifiedIndex, SSMContextEngine
│   ├── bridge/                      # Hash/FastEmbed text embedder & XML CognitiveFrameRenderer
│   ├── routing/                     # SkillRouter & salience-guided Tool Output Distiller
│   ├── agents/                      # PlannerAgent, ExecutorAgent, AgentOrchestrator, Gemini/OpenAI clients
│   └── tools/                       # Pinned memory tools & 30 multi-domain sample skills
├── scripts/
│   ├── demo_closed_loop.py          # Closed-loop demo (offline, Gemini, or OpenAI-compatible)
│   ├── calibrate_ssm_contrastive.py # InfoNCE contrastive calibration over SSM projections
│   └── test_live_gemini.py          # Live end-to-end verification with Gemini API
└── tests/
    ├── unit/                        # Raw store, SSM math, UnifiedIndex, SkillRouter, Gemini client
    ├── integration/                 # Needle-in-a-haystack & closed-loop orchestrator tests
    └── benchmarks/                  # Compression ratio (BM-5.1) & calibration uplift (BM-5.2)
```

---

## Quick Start

### 1. Setup Environment
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

### 2. Run Full Test & Benchmark Suite
```powershell
.\.venv\Scripts\pytest.exe -v
```

### 3. Run Closed-Loop Demo
**Offline deterministic mode:**
```powershell
.\.venv\Scripts\python.exe scripts/demo_closed_loop.py --provider offline
```

**With Gemini API (`generativelanguage.googleapis.com`):**
```powershell
$env:GEMINI_API_KEY="<YOUR_GEMINI_API_KEY>"
.\.venv\Scripts\python.exe scripts/demo_closed_loop.py --provider gemini
```

**With OpenAI-compatible endpoint (Ollama / vLLM / OpenAI):**
```powershell
.\.venv\Scripts\python.exe scripts/demo_closed_loop.py --provider openai --api-base http://localhost:11434/v1 --model qwen2.5-coder:7b
```

### 4. Optional: Contrastive InfoNCE Calibration
```powershell
.\.venv\Scripts\python.exe scripts/calibrate_ssm_contrastive.py --trajectories 500 --epochs 8
```
