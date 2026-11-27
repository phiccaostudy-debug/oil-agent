"""SSMContextEngine: O(1) stateful context compressor, Active Sketch manager, and HSOP retriever."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from ssm_agent.bridge.embedder import extract_structural_features
from ssm_agent.bridge.frame_renderer import CognitiveFrameRenderer
from ssm_agent.core.exceptions import CheckpointCompatibilityError
from ssm_agent.core.protocols import SelectiveSSMBackbone, TextEmbedder
from ssm_agent.core.types import (
    ByteSpanPointer,
    CompressedStateBriefing,
    EventType,
    MemoryRecord,
    NodeKind,
    RetrievedMemoryChunk,
    SSMHiddenState,
    UnifiedIndexNode,
)
from ssm_agent.memory.raw_store import RawMemoryStore, estimate_token_count

from .backbones.pytorch_s6 import RMSNorm
from .sketch import ActiveStateSketch, SketchEntryMeta
from .unified_index import UnifiedStateIndex


class _ProjectionHeadSuite(nn.Module):
    """Nhóm ma trận chiếu nhẹ (~0.6M params) kết nối Embedder, SSM State và Unified Manifold."""

    def __init__(self, embedding_dim: int, d_model: int, d_route: int) -> None:
        super().__init__()
        self.p_emb = nn.Linear(embedding_dim, d_model, bias=False)
        self.w_meta = nn.Linear(32, d_model, bias=False)
        self.in_norm = RMSNorm(d_model)

        self.w_sem = nn.Linear(d_model, d_route, bias=False)
        self.w_ctx_mem = nn.Linear(d_model, d_route, bias=False)
        self.w_ctx_skill = nn.Linear(d_model, d_route, bias=False)

        self.w_u = nn.Linear(embedding_dim, d_model, bias=False)
        self.z_norm = RMSNorm(d_model)
        self.w_shared = nn.Linear(d_model, d_route, bias=False)
        self.w_gate_mem = nn.Linear(d_model, d_route, bias=True)
        self.w_gate_skill = nn.Linear(d_model, d_route, bias=True)

        self.w_goal = nn.Linear(d_model, d_route, bias=False)
        self.w_traj = nn.Linear(d_model, d_route, bias=False)
        self.w_anom = nn.Linear(d_model, d_route, bias=False)

        # Day-1 isometric orthogonal init so semantic inner products work immediately zero-shot
        nn.init.orthogonal_(self.p_emb.weight)
        nn.init.normal_(self.w_meta.weight, std=0.05)
        nn.init.orthogonal_(self.w_sem.weight)
        nn.init.orthogonal_(self.w_ctx_mem.weight)
        nn.init.orthogonal_(self.w_ctx_skill.weight)

        with torch.no_grad():
            self.w_u.weight.copy_(self.p_emb.weight)
            self.w_shared.weight.copy_(self.w_sem.weight)
            self.w_ctx_skill.weight.copy_(self.w_sem.weight)
            self.w_goal.weight.copy_(self.w_sem.weight)
            self.w_traj.weight.copy_(self.w_sem.weight)
            self.w_anom.weight.copy_(self.w_sem.weight)

        nn.init.normal_(self.w_gate_mem.weight, std=0.02)
        nn.init.constant_(self.w_gate_mem.bias, 2.5)
        nn.init.normal_(self.w_gate_skill.weight, std=0.02)
        nn.init.constant_(self.w_gate_skill.bias, 2.5)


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
    ) -> None:
        self._raw_store = raw_store
        self._unified_index = unified_index
        self._backbone = backbone
        self._embedder = embedder
        self._d_route = d_route

        self._projections = _ProjectionHeadSuite(
            embedding_dim=embedder.embedding_dim,
            d_model=backbone.d_model,
            d_route=d_route,
        )
        self._sketch = ActiveStateSketch(
            max_entries=max_sketch_entries,
            prune_threshold=sketch_prune_threshold,
        )
        self._renderer = CognitiveFrameRenderer()

        self._state = SSMHiddenState(
            step=0,
            layer_states=backbone.init_state(),
            active_sketch={},
            last_salience=0.0,
            last_surprise_score=0.0,
        )
        self._last_y = torch.zeros(backbone.d_model, dtype=torch.float32)
        self._prev_x_ema = torch.zeros(backbone.d_model, dtype=torch.float32)
        self._goal_record: MemoryRecord | None = None
        self._recent_anomalies: list[tuple[str, float, ByteSpanPointer, str]] = []

    @property
    def backbone(self) -> SelectiveSSMBackbone:
        return self._backbone

    @property
    def projections(self) -> nn.Module:
        return self._projections

    def trainable_parameters(self) -> list[nn.Parameter]:
        params = list(self._projections.parameters())
        if isinstance(self._backbone, nn.Module):
            params.extend(self._backbone.parameters())
        return params

    def _pool_hidden_state(self, layer_states: torch.Tensor) -> torch.Tensor:
        """Gộp trạng thái ẩn [num_layers, d_model, d_state] thành vector [d_model]."""
        last_layer = layer_states[-1]
        weights = torch.linspace(1.0, 0.25, steps=last_layer.shape[-1], device=last_layer.device)
        pooled = (last_layer * weights.unsqueeze(0)).mean(dim=-1)
        return F.normalize(pooled + 1e-6 * torch.ones_like(pooled), dim=-1)

    def encode_event_vector(self, record: MemoryRecord, raw_text: str) -> torch.Tensor:
        e_t = self._embedder.encode_texts([raw_text])[0]
        f_meta = extract_structural_features(record, raw_text)
        x_raw = self._projections.p_emb(e_t) + 0.15 * self._projections.w_meta(f_meta)
        return self._projections.in_norm(x_raw)

    def encode_skill_keys(
        self,
        skill_card_text: str,
        precondition_text: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            embs = self._embedder.encode_texts([skill_card_text, precondition_text])
            x_card = self._projections.in_norm(self._projections.p_emb(embs[0]))
            x_pre = self._projections.in_norm(self._projections.p_emb(embs[1]))
            k_sem = F.normalize(self._projections.w_sem(x_card), dim=-1)
            k_ctx = F.normalize(self._projections.w_ctx_skill(x_pre), dim=-1)
        return k_sem, k_ctx

    def _compute_cos_novelty(self, x_t: torch.Tensor) -> float:
        if self._state.step == 0 or float(self._prev_x_ema.norm().item()) < 1e-6:
            return 0.85
        sim = float(F.cosine_similarity(x_t.unsqueeze(0), self._prev_x_ema.unsqueeze(0)).item())
        return max(0.0, 1.0 - sim)

    def _compute_novelty_prior(
        self,
        x_t: torch.Tensor,
        event_type: EventType,
        has_error_anchors: bool,
    ) -> float:
        cos_novelty = self._compute_cos_novelty(x_t)
        error_boost = 0.95 if (event_type == EventType.ERROR_EVENT or has_error_anchors) else 0.0
        return cos_novelty + error_boost

    def ingest(
        self,
        record: MemoryRecord,
        raw_text: str,
    ) -> tuple[SSMHiddenState, float, float]:
        with torch.no_grad():
            x_t = self.encode_event_vector(record, raw_text)
            is_passive_read = raw_text.lstrip().startswith(("File: ", "GIT_STATUS:", "[ptr:"))
            has_err = record.event_type == EventType.ERROR_EVENT or (
                len(record.anchors.error_codes) > 0 and not is_passive_read
            )
            cos_novelty = self._compute_cos_novelty(x_t)
            novelty_prior = cos_novelty + (0.95 if has_err else 0.0)
            y_t, next_states, last_a_bar, last_write_term = self._backbone.step(
                x_t,
                self._state.layer_states,
                novelty_prior=novelty_prior,
            )

            write_norm = float(torch.linalg.matrix_norm(last_write_term, ord="fro").item())
            state_norm = float(torch.linalg.matrix_norm(next_states[-1], ord="fro").item())
            salience_gamma = write_norm / (state_norm + 1e-6)
            raw_surprise = 0.32 * cos_novelty + 0.42 * salience_gamma + (0.90 if has_err else 0.0)
            surprise_score = float(math.tanh(raw_surprise))

            # Update running EMA of incoming event representation
            if self._state.step == 0:
                self._prev_x_ema = F.normalize(x_t.detach(), dim=-1)
            else:
                self._prev_x_ema = F.normalize(0.75 * self._prev_x_ema + 0.25 * x_t.detach(), dim=-1)

            new_step = self._state.step + 1
            sketch_meta = SketchEntryMeta(
                chunk_id=record.chunk_id,
                sequence_num=record.sequence_num,
                step_ingested=new_step,
                event_type=record.event_type,
                initial_salience=salience_gamma,
                surprise_score=surprise_score,
                pointer=record.pointer,
                preview=record.raw_preview,
            )
            active_sketch = self._sketch.step_update(
                last_a_bar=last_a_bar,
                new_chunk_id=record.chunk_id,
                new_write_term=last_write_term,
                meta=sketch_meta,
            )

            self._state = SSMHiddenState(
                step=new_step,
                layer_states=next_states,
                active_sketch=active_sketch,
                last_salience=salience_gamma,
                last_surprise_score=surprise_score,
            )
            self._last_y = y_t

            if record.event_type == EventType.USER_INPUT and self._goal_record is None:
                self._goal_record = record
            elif record.event_type == EventType.USER_INPUT:
                self._goal_record = record

            if record.event_type == EventType.ERROR_EVENT or surprise_score >= 0.65:
                self._recent_anomalies.append(
                    (record.chunk_id, surprise_score, record.pointer, record.raw_preview)
                )
                if len(self._recent_anomalies) > 12:
                    self._recent_anomalies = self._recent_anomalies[-12:]

            k_sem = F.normalize(self._projections.w_sem(x_t), dim=-1)
            pooled_h = self._pool_hidden_state(next_states)
            k_ctx = F.normalize(self._projections.w_ctx_mem(pooled_h), dim=-1)
            node = UnifiedIndexNode(
                node_id=f"mem:{record.chunk_id}",
                node_kind=NodeKind.MEMORY_CHUNK,
                semantic_key=k_sem,
                state_affinity_key=k_ctx,
                salience=salience_gamma,
                created_step=new_step,
                target_id=record.chunk_id,
            )
            self._unified_index.upsert_node(node)

        return self._state, salience_gamma, surprise_score

    def ingest_batch(
        self,
        items: Sequence[tuple[MemoryRecord, str]],
    ) -> tuple[SSMHiddenState, list[float], float]:
        saliences: list[float] = []
        peak_surprise = 0.0
        for rec, text in items:
            _, sal, surp = self.ingest(rec, text)
            saliences.append(sal)
            if surp > peak_surprise:
                peak_surprise = surp
        return self._state, saliences, peak_surprise

    def project_routing_queries(
        self,
        intent_text: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            pooled_h = self._pool_hidden_state(self._state.layer_states)
            y_normed = F.normalize(self._last_y + 1e-6 * torch.ones_like(self._last_y), dim=-1)
            if intent_text and intent_text.strip():
                u_emb = self._embedder.encode_texts([intent_text])[0]
                u_proj = F.normalize(self._projections.w_u(u_emb), dim=-1)
                z_sem = self._projections.z_norm(u_proj + 0.15 * y_normed)
                z_ctx = self._projections.z_norm(0.50 * pooled_h + 0.50 * u_proj)
            else:
                z_sem = self._projections.z_norm(y_normed + 0.35 * pooled_h)
                z_ctx = self._projections.z_norm(pooled_h)

            base_sem = self._projections.w_shared(z_sem)
            gate_mem = torch.sigmoid(self._projections.w_gate_mem(z_ctx))
            gate_skill = torch.sigmoid(self._projections.w_gate_skill(z_ctx))

            q_sem = F.normalize(base_sem, dim=-1)
            q_ctx_mem = F.normalize(self._projections.w_ctx_mem(z_ctx) * gate_mem, dim=-1)
            q_ctx_skill = F.normalize(self._projections.w_ctx_skill(z_ctx) * gate_skill, dim=-1)
        return q_sem, q_ctx_mem, q_ctx_skill

    def project_routing_queries_differentiable(
        self,
        layer_states: torch.Tensor,
        last_y: torch.Tensor,
        intent_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Phiên bản giữ autograd graph phục vụ scripts/calibrate_ssm_contrastive.py."""
        pooled_h = self._pool_hidden_state(layer_states)
        u_proj = F.normalize(self._projections.w_u(intent_emb), dim=-1)
        y_normed = F.normalize(last_y + 1e-6 * torch.ones_like(last_y), dim=-1)
        z_sem = self._projections.z_norm(u_proj + 0.15 * y_normed)
        z_ctx = self._projections.z_norm(0.50 * pooled_h + 0.50 * u_proj)

        q_sem = F.normalize(self._projections.w_shared(z_sem), dim=-1)
        gate_skill = torch.sigmoid(self._projections.w_gate_skill(z_ctx))
        q_ctx_skill = F.normalize(self._projections.w_ctx_skill(z_ctx) * gate_skill, dim=-1)
        return q_sem, q_ctx_skill

    def project_current_state_key(self) -> torch.Tensor:
        with torch.no_grad():
            pooled_h = self._pool_hidden_state(self._state.layer_states)
            return F.normalize(self._projections.w_ctx_mem(pooled_h), dim=-1)

    def build_planner_context(
        self,
        active_user_goal: str,
        token_budget: int = 800,
    ) -> CompressedStateBriefing:
        with torch.no_grad():
            pooled_h = self._pool_hidden_state(self._state.layer_states)
            z_traj = F.normalize(self._projections.w_traj(pooled_h + 0.35 * self._last_y), dim=-1)

        ranked_sketch = self._sketch.get_ranked_entries()
        traj_items: list[tuple[str, float, str, ByteSpanPointer, str]] = []
        seen_cids: set[str] = set()

        for meta, surv in ranked_sketch[:8]:
            traj_items.append(
                (meta.chunk_id, surv, str(meta.event_type), meta.pointer, meta.preview)
            )
            seen_cids.add(meta.chunk_id)

        if len(traj_items) < 4:
            mem_hits = self._unified_index.query(
                q_sem=z_traj,
                q_ctx=z_traj,
                node_kind=NodeKind.MEMORY_CHUNK,
                top_k=6,
            )
            for node, sem_s, ctx_s in mem_hits:
                if node.target_id in seen_cids:
                    continue
                rec = self._raw_store.get_record(node.target_id)
                if rec is not None:
                    score = max(0.0, 0.5 * sem_s + 0.5 * ctx_s)
                    traj_items.append(
                        (rec.chunk_id, score, str(rec.event_type), rec.pointer, rec.raw_preview)
                    )
                    seen_cids.add(rec.chunk_id)

        anom_items = list(self._recent_anomalies[-4:])
        goal_ptr = self._goal_record.pointer if self._goal_record is not None else None
        total_raw = self._raw_store.count_records(top_level_only=False)

        return self._renderer.render(
            step=self._state.step,
            total_raw_records=total_raw,
            surprise_score=self._state.last_surprise_score,
            active_goal_digest=active_user_goal,
            goal_pointer=goal_ptr,
            trajectory_items=traj_items,
            anomaly_items=anom_items,
            token_budget=token_budget,
        )

    def retrieve_on_demand(
        self,
        query: str,
        anchor_hints: Sequence[str] | None = None,
        top_k: int = 5,
        max_total_tokens: int = 1200,
    ) -> list[RetrievedMemoryChunk]:
        q_sem, q_ctx_mem, _ = self.project_routing_queries(query)

        # Union candidates from UnifiedStateIndex (vector) AND FTS5 Symbolic Anchors (exact symbols)
        vec_hits = self._unified_index.query(
            q_sem=q_sem,
            q_ctx=q_ctx_mem,
            node_kind=NodeKind.MEMORY_CHUNK,
            top_k=max(24, top_k * 5),
            alpha_sem=0.60,
            beta_ctx=0.40,
        )
        anchor_scores = self._raw_store.search_anchors(
            query=query,
            anchor_hints=anchor_hints,
            limit=max(24, top_k * 5),
        )
        survival_scores = self._sketch.get_survival_scores()

        vec_map: dict[str, tuple[float, float]] = {
            node.target_id: (sem_s, ctx_s)
            for node, sem_s, ctx_s in vec_hits
        }
        candidate_ids = set(vec_map.keys()) | set(anchor_scores.keys())
        if not candidate_ids:
            return []

        scored: list[tuple[MemoryRecord, float, float, float, float]] = []
        for cid in candidate_ids:
            rec = self._raw_store.get_record(cid)
            if rec is None:
                continue
            if cid in vec_map:
                sem_s, ctx_s = vec_map[cid]
            else:
                # Direct semantic check for anchor-only candidates
                node_pos = self._unified_index._id_to_pos.get(f"mem:{cid}")
                if node_pos is not None:
                    sem_s = float((self._unified_index._sem_buf[node_pos] @ q_sem).item())
                    ctx_s = float((self._unified_index._ctx_buf[node_pos] @ q_ctx_mem).item())
                else:
                    sem_s, ctx_s = 0.0, 0.0

            anc_s = anchor_scores.get(cid, 0.0)
            surv_s = survival_scores.get(cid, 0.0)
            total = 0.35 * sem_s + 0.20 * ctx_s + 0.65 * anc_s + 0.08 * surv_s
            scored.append((rec, total, sem_s, ctx_s, anc_s))

        scored.sort(key=lambda item: item[1], reverse=True)

        results: list[RetrievedMemoryChunk] = []
        used_tokens = 0
        seen_parents: set[str] = set()

        for rec, total, sem_s, ctx_s, anc_s in scored:
            # Prefer granular sub-chunk over giant root chunk if both appear
            if rec.pointer.parent_chunk_id is None and rec.chunk_id in seen_parents:
                continue
            exact_text = self._raw_store.dereference(rec.pointer, verify_checksum=True)
            tok = estimate_token_count(exact_text)
            if results and used_tokens + tok > max_total_tokens:
                continue
            results.append(
                RetrievedMemoryChunk(
                    record=rec,
                    exact_content=exact_text,
                    total_score=total,
                    semantic_score=sem_s,
                    state_trajectory_score=ctx_s,
                    anchor_lexical_score=anc_s,
                    verified_integrity=True,
                )
            )
            used_tokens += tok
            if rec.pointer.parent_chunk_id:
                seen_parents.add(rec.pointer.parent_chunk_id)
            if len(results) >= top_k:
                break

        return results

    def get_state(self) -> SSMHiddenState:
        return self._state

    def save_checkpoint(self, checkpoint_path: Path) -> None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        tensors: dict[str, torch.Tensor] = {
            "state.layer_states": self._state.layer_states.detach().cpu(),
            "state.last_y": self._last_y.detach().cpu(),
            "state.prev_x_ema": self._prev_x_ema.detach().cpu(),
        }
        for k, v in self._projections.state_dict().items():
            tensors[f"proj.{k}"] = v.detach().cpu()
        if isinstance(self._backbone, nn.Module):
            for k, v in self._backbone.state_dict().items():
                tensors[f"backbone.{k}"] = v.detach().cpu()

        sketch_tensors = self._sketch.export_tensors()
        sketch_order = list(sketch_tensors.keys())
        for idx, cid in enumerate(sketch_order):
            tensors[f"sketch.{idx}"] = sketch_tensors[cid].detach().cpu()

        save_file(tensors, str(checkpoint_path))

        sketch_meta = self._sketch.export_meta()
        meta_obj: dict[str, Any] = {
            "d_model": self._backbone.d_model,
            "d_state": self._backbone.d_state,
            "num_layers": self._backbone.num_layers,
            "d_route": self._d_route,
            "step": self._state.step,
            "last_salience": self._state.last_salience,
            "last_surprise_score": self._state.last_surprise_score,
            "goal_chunk_id": self._goal_record.chunk_id if self._goal_record else None,
            "sketch_order": sketch_order,
            "sketch_meta": {
                cid: {
                    "chunk_id": m.chunk_id,
                    "sequence_num": m.sequence_num,
                    "step_ingested": m.step_ingested,
                    "event_type": str(m.event_type),
                    "initial_salience": m.initial_salience,
                    "surprise_score": m.surprise_score,
                    "preview": m.preview,
                }
                for cid, m in sketch_meta.items()
            },
        }
        checkpoint_path.with_suffix(".meta.json").write_text(
            json.dumps(meta_obj, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load_checkpoint(self, checkpoint_path: Path) -> None:
        checkpoint_path = Path(checkpoint_path)
        meta_path = checkpoint_path.with_suffix(".meta.json")
        if not checkpoint_path.exists() or not meta_path.exists():
            raise CheckpointCompatibilityError(f"Checkpoint files not found at {checkpoint_path}")

        meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            int(meta_obj["d_model"]) != self._backbone.d_model
            or int(meta_obj["d_state"]) != self._backbone.d_state
            or int(meta_obj["num_layers"]) != self._backbone.num_layers
            or int(meta_obj["d_route"]) != self._d_route
        ):
            raise CheckpointCompatibilityError("Checkpoint dimensions do not match current SSMContextEngine.")

        tensors = load_file(str(checkpoint_path), device="cpu")

        proj_sd = {k[len("proj."):]: v for k, v in tensors.items() if k.startswith("proj.")}
        self._projections.load_state_dict(proj_sd)

        if isinstance(self._backbone, nn.Module):
            bb_sd = {k[len("backbone."):]: v for k, v in tensors.items() if k.startswith("backbone.")}
            if bb_sd:
                self._backbone.load_state_dict(bb_sd)

        restored_tensors: dict[str, torch.Tensor] = {}
        restored_meta: dict[str, SketchEntryMeta] = {}
        for idx, cid in enumerate(meta_obj.get("sketch_order", [])):
            t_key = f"sketch.{idx}"
            if t_key in tensors and cid in meta_obj["sketch_meta"]:
                m_dict = meta_obj["sketch_meta"][cid]
                rec = self._raw_store.get_record(cid)
                if rec is not None:
                    restored_tensors[cid] = tensors[t_key]
                    restored_meta[cid] = SketchEntryMeta(
                        chunk_id=cid,
                        sequence_num=int(m_dict["sequence_num"]),
                        step_ingested=int(m_dict["step_ingested"]),
                        event_type=EventType(m_dict["event_type"]),
                        initial_salience=float(m_dict["initial_salience"]),
                        surprise_score=float(m_dict["surprise_score"]),
                        pointer=rec.pointer,
                        preview=m_dict["preview"],
                    )

        self._sketch.restore(restored_tensors, restored_meta)
        self._last_y = tensors["state.last_y"].clone()
        self._prev_x_ema = tensors["state.prev_x_ema"].clone()
        self._state = SSMHiddenState(
            step=int(meta_obj["step"]),
            layer_states=tensors["state.layer_states"].clone(),
            active_sketch=self._sketch._tensors,
            last_salience=float(meta_obj["last_salience"]),
            last_surprise_score=float(meta_obj["last_surprise_score"]),
        )
        goal_cid = meta_obj.get("goal_chunk_id")
        self._goal_record = self._raw_store.get_record(goal_cid) if goal_cid else None
