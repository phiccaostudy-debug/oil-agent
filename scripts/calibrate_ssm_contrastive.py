"""Contrastive InfoNCE calibration for SSMContextEngine + PurePyTorchSelectiveSSM (BM-5.2)."""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ssm_agent.bridge.embedder import DeterministicHashEmbedder, extract_structural_features
from ssm_agent.core.types import AnchorMetadata, ByteSpanPointer, EventType, MemoryRecord, SkillDescriptor
from ssm_agent.memory import RawMemoryStore
from ssm_agent.routing import SkillRouter
from ssm_agent.ssm import PurePyTorchSelectiveSSM, SSMContextEngine, UnifiedStateIndex
from ssm_agent.tools import build_sample_30_skills


@dataclass(frozen=True)
class SyntheticTrajectory:
    domain: str
    context_events: tuple[tuple[EventType, str], ...]
    ambiguous_intent: str
    target_skill_id: str
    target_memory_idx: int
    memory_query: str


_DOMAIN_CONTEXTS: dict[str, tuple[str, list[str]]] = {
    "sql": (
        "sql_check_active_locks",
        [
            "PostgreSQL transaction on table orders waiting on schema lock in pg_stat_activity.",
            "Alembic migration rev_042 inspecting foreign key legacy_uid referencing users(id).",
            "Relational database vacuum and btree index contention observed on shard_04.",
        ],
    ),
    "git": (
        "git_diff_file",
        [
            "Working tree branch feature/ssm-routing shows modified tracked source files.",
            "Recent commit HEAD~2 altered module signatures in repository checkout.",
            "Staged hunk conflict detected across local git branch refs.",
        ],
    ),
    "fs": (
        "fs_search_grep",
        [
            "Local workspace directory traversal scanning YAML and Python files on disk.",
            "Filesystem inode permissions and configuration file paths under /etc/app.",
            "Directory listing revealed unparsed configuration templates in workspace.",
        ],
    ),
    "http": (
        "http_check_health",
        [
            "Outbound REST webhook endpoint returned HTTP 502 gateway response.",
            "TLS handshake and HTTP/1.1 keep-alive probe targeting api.internal/healthz.",
            "Remote JSON API client experienced upstream gateway status anomaly.",
        ],
    ),
    "docker": (
        "docker_container_logs",
        [
            "Container runtime bridge network overlay2 reported restarting service pod.",
            "Docker Compose stack worker container exited with code 137 OOM.",
            "Daemon container ps status indicates unhealthy container_id=web_api_2.",
        ],
    ),
    "math": (
        "math_percentile_stats",
        [
            "Floating-point telemetry series containing p50, p95, and variance samples.",
            "Numerical matrix Frobenius norm and linear regression residuals computed.",
            "Quantitative unit conversion across millisecond latency arrays.",
        ],
    ),
}

# Surface-ambiguous intents where the domain is ONLY inferable from prior SSM hidden state h_t
_AMBIGUOUS_INTENTS: tuple[str, ...] = (
    "Operation stalled after 3000ms; inspect the blocking cause and gather diagnostics.",
    "Verify current state of the active resource and collect detailed trace output.",
    "Diagnose the anomaly reported in the previous step before taking corrective action.",
)

_AMBIGUOUS_MEM_QUERIES: tuple[str, ...] = (
    "Recall the earlier diagnostic clue that explains the active blocker.",
    "Retrieve the initial context configuration mentioned before the failure.",
)


def generate_synthetic_trajectories(
    n_trajectories: int = 500,
    seed: int = 42,
) -> list[SyntheticTrajectory]:
    rng = random.Random(seed)
    domains = list(_DOMAIN_CONTEXTS.keys())
    trajectories: list[SyntheticTrajectory] = []

    for i in range(n_trajectories):
        dom = domains[i % len(domains)]
        target_skill, ctx_pool = _DOMAIN_CONTEXTS[dom]
        ev0 = (EventType.USER_INPUT, f"Task #{i}: resolve production incident in subsystem.")
        ev1_text = rng.choice(ctx_pool) + f" [trace_id={i:04d}]"
        ev2_text = rng.choice(ctx_pool) + f" [seq={i % 19}]"
        ev3 = (EventType.SYSTEM_NOTE, f"Routine checkpoint tick={i % 11} status=pending")

        trajectories.append(
            SyntheticTrajectory(
                domain=dom,
                context_events=(ev0, (EventType.TOOL_OUTPUT, ev1_text), (EventType.ERROR_EVENT, ev2_text), ev3),
                ambiguous_intent=rng.choice(_AMBIGUOUS_INTENTS),
                target_skill_id=target_skill,
                target_memory_idx=1,
                memory_query=rng.choice(_AMBIGUOUS_MEM_QUERIES),
            )
        )
    rng.shuffle(trajectories)
    return trajectories


def _make_dummy_record(seq: int, ev_type: EventType, text: str) -> MemoryRecord:
    return MemoryRecord(
        chunk_id=f"syn_{seq}",
        sequence_num=seq,
        timestamp_utc=0.0,
        event_type=ev_type,
        step_id="syn",
        pointer=ByteSpanPointer(
            chunk_id=f"syn_{seq}",
            file_path="synthetic",
            byte_offset=0,
            byte_length=len(text.encode("utf-8")),
            sha256="0" * 64,
        ),
        anchors=AnchorMetadata(),
        token_count=max(1, len(text.split())),
        raw_preview=text[:80],
    )


def evaluate_recall_at_k(
    engine: SSMContextEngine,
    router: SkillRouter,
    eval_trajs: Sequence[SyntheticTrajectory],
    skill_list: list[SkillDescriptor],
    k: int = 5,
) -> tuple[float, float]:
    """Đánh giá Recall@5 của SkillRouter và Memory State Retrieval trên tập kiểm thử."""
    skill_hits = 0
    mem_hits = 0

    for traj_idx, traj in enumerate(eval_trajs):
        # Reset recurrent state cleanly for each independent trajectory
        engine._state.layer_states = engine.backbone.init_state()
        engine._state.step = 0
        engine._last_y = torch.zeros(engine.backbone.d_model, dtype=torch.float32)
        engine._prev_x_ema = torch.zeros(engine.backbone.d_model, dtype=torch.float32)

        mem_keys_sem: list[torch.Tensor] = []
        mem_keys_ctx: list[torch.Tensor] = []

        with torch.no_grad():
            for step_i, (ev_type, txt) in enumerate(traj.context_events):
                rec = _make_dummy_record(traj_idx * 10 + step_i, ev_type, txt)
                x_t = engine.encode_event_vector(rec, txt)
                nov = engine._compute_novelty_prior(x_t, ev_type, ev_type == EventType.ERROR_EVENT)
                y_t, next_h, _, _ = engine.backbone.step(x_t, engine._state.layer_states, novelty_prior=nov)
                engine._state.layer_states = next_h
                engine._state.step += 1
                engine._last_y = y_t
                engine._prev_x_ema = F.normalize(x_t, dim=-1) if step_i == 0 else F.normalize(0.75 * engine._prev_x_ema + 0.25 * x_t, dim=-1)

                pooled_h = engine._pool_hidden_state(next_h)
                mem_keys_sem.append(F.normalize(engine._projections.w_sem(x_t), dim=-1))
                mem_keys_ctx.append(F.normalize(engine._projections.w_ctx_mem(pooled_h), dim=-1))

            # Skill Recall@K using routed query (state h_t + ambiguous intent)
            routed = router.select_top_k_skills(traj.ambiguous_intent, top_k=k, mmr_lambda=0.85)
            routed_ids = [r.descriptor.skill_id for r in routed]
            if traj.target_skill_id in routed_ids[:k]:
                skill_hits += 1

            # Memory State Recall@1 against distractor chunks from other domains
            q_sem_m, q_ctx_m, _ = engine.project_routing_queries(traj.memory_query)
            target_sem = mem_keys_sem[traj.target_memory_idx]
            target_ctx = mem_keys_ctx[traj.target_memory_idx]
            target_score = float((0.3 * (q_sem_m @ target_sem) + 0.7 * (q_ctx_m @ target_ctx)).item())

            # Compare against 5 distractor domain chunks
            distractor_scores: list[float] = []
            for d_dom, (_, d_pool) in _DOMAIN_CONTEXTS.items():
                if d_dom == traj.domain:
                    continue
                d_txt = d_pool[0]
                d_rec = _make_dummy_record(999, EventType.TOOL_OUTPUT, d_txt)
                d_x = engine.encode_event_vector(d_rec, d_txt)
                _, d_h, _, _ = engine.backbone.step(d_x, engine.backbone.init_state(), novelty_prior=0.8)
                d_sem = F.normalize(engine._projections.w_sem(d_x), dim=-1)
                d_ctx = F.normalize(engine._projections.w_ctx_mem(engine._pool_hidden_state(d_h)), dim=-1)
                distractor_scores.append(float((0.3 * (q_sem_m @ d_sem) + 0.7 * (q_ctx_m @ d_ctx)).item()))

            if target_score > max(distractor_scores):
                mem_hits += 1

    n = max(1, len(eval_trajs))
    return skill_hits / n, mem_hits / n


def run_contrastive_calibration(
    num_trajectories: int = 500,
    epochs: int = 8,
    checkpoint_out: Path | None = None,
    seed: int = 42,
) -> dict[str, float]:
    torch.manual_seed(seed)
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="smca_calib_") as tmp_dir:
        store = RawMemoryStore(Path(tmp_dir))
        try:
            idx = UnifiedStateIndex(d_route=256)
            bb = PurePyTorchSelectiveSSM(d_model=256, d_state=64, num_layers=2)
            emb = DeterministicHashEmbedder(embedding_dim=384)
            engine = SSMContextEngine(raw_store=store, unified_index=idx, backbone=bb, embedder=emb, d_route=256)
            router = SkillRouter(ssm_engine=engine, raw_store=store, unified_index=idx, embedder=emb)

            skills = build_sample_30_skills()
            skill_descriptors = [d for d, _ in skills]
            skill_id_to_idx = {d.skill_id: i for i, d in enumerate(skill_descriptors)}
            for desc, fn in skills:
                router.register_skill(desc, fn)

            # Pre-encode static embedder vectors for all 30 skills once
            skill_card_texts = [
                f"{d.name} ({d.skill_id}): {d.description} Parameters: {', '.join(d.parameters_json_schema.get('properties', {}).keys())}."
                for d in skill_descriptors
            ]
            skill_pre_texts = [
                f"{d.when_to_use} Preconditions: {'; '.join(d.preconditions)}"
                for d in skill_descriptors
            ]
            with torch.no_grad():
                skill_card_embs = emb.encode_texts(skill_card_texts)
                skill_pre_embs = emb.encode_texts(skill_pre_texts)

            trajs = generate_synthetic_trajectories(n_trajectories=num_trajectories, seed=seed)
            split = int(0.8 * len(trajs))
            train_trajs = trajs[:split]
            eval_trajs = trajs[split:]

            # Pre-encode trajectory texts with frozen embedder
            all_intent_embs: dict[str, torch.Tensor] = {}
            all_ctx_embs: dict[str, torch.Tensor] = {}
            unique_texts = {t.ambiguous_intent for t in trajs} | {t.memory_query for t in trajs}
            for t in trajs:
                for _, txt in t.context_events:
                    unique_texts.add(txt)
            unique_list = list(unique_texts)
            with torch.no_grad():
                enc_mat = emb.encode_texts(unique_list)
            for s, vec in zip(unique_list, enc_mat):
                all_intent_embs[s] = vec
                all_ctx_embs[s] = vec

            pre_skill_r5, pre_mem_acc = evaluate_recall_at_k(engine, router, eval_trajs, skill_descriptors, k=5)

            # Contrastive InfoNCE training over SSM + projection parameters
            optimizer = torch.optim.AdamW(engine.trainable_parameters(), lr=1.5e-3, weight_decay=1e-4)
            temperature = 0.08
            rng = random.Random(seed)
            batch_size = 16

            for _epoch in range(epochs):
                rng.shuffle(train_trajs)
                for b_start in range(0, len(train_trajs), batch_size):
                    batch = train_trajs[b_start : b_start + batch_size]
                    if len(batch) < 4:
                        continue

                    optimizer.zero_grad()

                    # Differentiable skill keys for all 30 skills
                    x_cards = engine._projections.in_norm(engine._projections.p_emb(skill_card_embs))
                    x_pres = engine._projections.in_norm(engine._projections.p_emb(skill_pre_embs))
                    k_sem_skills = F.normalize(engine._projections.w_sem(x_cards), dim=-1)
                    k_ctx_skills = F.normalize(engine._projections.w_ctx_skill(x_pres), dim=-1)

                    skill_logits_list: list[torch.Tensor] = []
                    skill_targets: list[int] = []
                    mem_q_list: list[torch.Tensor] = []
                    mem_k_list: list[torch.Tensor] = []

                    for idx_in_b, traj in enumerate(batch):
                        h_state = engine.backbone.init_state()
                        y_t = torch.zeros(engine.backbone.d_model, dtype=torch.float32)
                        prev_ema = torch.zeros(engine.backbone.d_model, dtype=torch.float32)
                        target_mem_k: torch.Tensor | None = None

                        for step_i, (ev_type, txt) in enumerate(traj.context_events):
                            rec = _make_dummy_record(step_i, ev_type, txt)
                            f_meta = extract_structural_features(rec, txt)
                            e_t = all_ctx_embs[txt]
                            x_t = engine._projections.in_norm(
                                engine._projections.p_emb(e_t) + 0.15 * engine._projections.w_meta(f_meta)
                            )
                            nov = 0.85 if step_i == 0 else max(0.0, 1.0 - float(F.cosine_similarity(x_t.detach().unsqueeze(0), prev_ema.unsqueeze(0)).item()))
                            if ev_type == EventType.ERROR_EVENT:
                                nov += 0.95
                            y_t, h_state, _, _ = engine.backbone.step(x_t, h_state, novelty_prior=nov)
                            prev_ema = F.normalize(x_t.detach(), dim=-1) if step_i == 0 else F.normalize(0.75 * prev_ema + 0.25 * x_t.detach(), dim=-1)

                            if step_i == traj.target_memory_idx:
                                pooled_m = engine._pool_hidden_state(h_state)
                                target_mem_k = F.normalize(engine._projections.w_ctx_mem(pooled_m), dim=-1)

                        q_sem, q_ctx_skill = engine.project_routing_queries_differentiable(
                            layer_states=h_state,
                            last_y=y_t,
                            intent_emb=all_intent_embs[traj.ambiguous_intent],
                        )
                        logits = (0.35 * (q_sem @ k_sem_skills.T) + 0.65 * (q_ctx_skill @ k_ctx_skills.T)) / temperature
                        skill_logits_list.append(logits)
                        skill_targets.append(skill_id_to_idx[traj.target_skill_id])

                        # Memory state query vs positive memory state key (with in-batch InfoNCE)
                        pooled_final = engine._pool_hidden_state(h_state)
                        q_mem = F.normalize(
                            engine._projections.w_ctx_mem(pooled_final)
                            * torch.sigmoid(engine._projections.w_gate_mem(pooled_final)),
                            dim=-1,
                        )
                        mem_q_list.append(q_mem)
                        assert target_mem_k is not None
                        mem_k_list.append(target_mem_k)

                    skill_loss = F.cross_entropy(
                        torch.stack(skill_logits_list, dim=0),
                        torch.tensor(skill_targets, dtype=torch.long),
                    )
                    q_mat = torch.stack(mem_q_list, dim=0)
                    k_mat = torch.stack(mem_k_list, dim=0)
                    mem_logits = (q_mat @ k_mat.T) / temperature
                    mem_targets = torch.arange(len(batch), dtype=torch.long)
                    mem_loss = F.cross_entropy(mem_logits, mem_targets)

                    loss = skill_loss + 0.5 * mem_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(engine.trainable_parameters(), 1.0)
                    optimizer.step()

            # Refresh UnifiedIndex skill keys with calibrated projections
            for desc, fn in skills:
                router.register_skill(desc, fn)

            post_skill_r5, post_mem_acc = evaluate_recall_at_k(engine, router, eval_trajs, skill_descriptors, k=5)

            if checkpoint_out is not None:
                engine.save_checkpoint(checkpoint_out)

            elapsed = time.perf_counter() - t_start
            return {
                "num_trajectories": float(num_trajectories),
                "epochs": float(epochs),
                "pre_skill_recall_at_5": pre_skill_r5,
                "post_skill_recall_at_5": post_skill_r5,
                "pre_mem_acc": pre_mem_acc,
                "post_mem_acc": post_mem_acc,
                "elapsed_seconds": elapsed,
            }
        finally:
            store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate SSMContextEngine via InfoNCE.")
    parser.add_argument("--trajectories", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--checkpoint-out", type=Path, default=Path("checkpoints/calibrated_ssm.safetensors"))
    args = parser.parse_args()

    metrics = run_contrastive_calibration(
        num_trajectories=args.trajectories,
        epochs=args.epochs,
        checkpoint_out=args.checkpoint_out,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
