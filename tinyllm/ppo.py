"""Phase 3 gated PPO arm (PLAN section 15.8).

Policy = S2; reference = frozen S2; reward model = frozen P3.1 checkpoint; value head
on the policy's final hidden state. Rollouts use the RLVR constraint prompts, so the
training log carries both the learned RM score and the true verifier pass rate — the
over-optimization probe for ch37. Pre-registered guard: stop if SFT held-out pair
loss exceeds 1.10x the S2 baseline (1.041977).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from tinyllm.grpo import FAMILIES, _load_split, _token_logps, evaluate_prompts, rollout_group
from tinyllm.lr import lr_at
from tinyllm.model import Llama
from tinyllm.reward import (
    RewardModel,
    _common_header,
    _md_table,
    load_phase_config,
    load_reward_model,
    sft_retention,
    write_md_report,
)
from tinyllm.sft import evaluate_pairs, template_sha256
from tinyllm.tokenizer import Tokenizer, sha256_file
from tinyllm.train import (
    autocast_policy,
    configure_device_fallbacks,
    init_from_checkpoint,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)
from tinyllm.verify import verify

HARD_STOP_LOSS = 1.041977  # 1.10 * 0.947252
SFT_HELDOUT_LIMIT = 0.994615


class ValueHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.fc = nn.Linear(d_model, 1, bias=False)
        nn.init.normal_(self.fc.weight, mean=0.0, std=0.02)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.fc(hidden.float()).squeeze(-1)


def _gae(
    rewards: np.ndarray, values: np.ndarray, *, gamma: float, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    last = 0.0
    for t in range(T - 1, -1, -1):
        next_v = values[t + 1] if t + 1 < T else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values


def _normalize_advantages(advantages: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Normalize active-token advantages to zero mean / unit std; keep padding zero."""
    if not bool(mask.any()):
        return advantages
    active = advantages[mask]
    mean = active.mean()
    std = active.std(unbiased=False).clamp_min(1e-6)
    return torch.where(mask, (advantages - mean) / std, torch.zeros_like(advantages))


def _combine_terminal_rewards(
    source: str,
    rm_scores,
    true_rewards,
    *,
    rm_weight: float = 1.0,
    verifier_weight: float = 1.0,
) -> np.ndarray:
    """Terminal reward before scale/clip: RM, verifier, or a linear mix (Recipe M)."""
    rm = np.asarray(rm_scores, dtype=np.float64)
    vr = np.asarray(true_rewards, dtype=np.float64)
    if source == "rm":
        return rm
    if source == "verifier":
        return vr
    if source == "mix":
        return float(rm_weight) * rm + float(verifier_weight) * vr
    raise ValueError(f"unknown reward source {source!r}")


def _evaluate_quality_bar(
    ppo_overall: float | None,
    ppo_families: dict,
    base_overall: float | None,
    base_families: dict,
    *,
    overall_delta_min: float,
    max_family_drop: float,
    min_families_improved: int,
    family_improve_min: float,
) -> dict:
    """Recipe M superiority bar: overall delta, worst family drop, improved-family count."""
    if ppo_overall is None or base_overall is None or not base_families:
        return {
            "available": False,
            "quality_bar_met": False,
            "overall_delta": None,
            "family_deltas": {},
        }
    deltas = {}
    for fam in FAMILIES:
        base = (base_families.get(fam) or {}).get("pass_rate")
        cur = (ppo_families.get(fam) or {}).get("pass_rate")
        if base is not None and cur is not None:
            deltas[fam] = float(cur) - float(base)
    if len(deltas) < len(FAMILIES):
        return {
            "available": False,
            "quality_bar_met": False,
            "overall_delta": None,
            "family_deltas": deltas,
        }
    overall_delta = float(ppo_overall) - float(base_overall)
    worst = min(deltas.values())
    improved = sum(1 for d in deltas.values() if d >= family_improve_min)
    met = (
        overall_delta >= overall_delta_min
        and worst >= -max_family_drop
        and improved >= min_families_improved
    )
    return {
        "available": True,
        "quality_bar_met": bool(met),
        "overall_delta": overall_delta,
        "overall_delta_min": overall_delta_min,
        "worst_family_delta": worst,
        "max_family_drop": max_family_drop,
        "families_improved": improved,
        "min_families_improved": min_families_improved,
        "family_improve_min": family_improve_min,
        "family_deltas": deltas,
    }


def _collate(
    records: list[dict], *, max_len: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max_len or max(len(r["prompt_ids"]) + len(r["completion_ids"]) for r in records)
    x = torch.full((len(records), max_len), 0, dtype=torch.long)
    labels = torch.full((len(records), max_len), -1, dtype=torch.long)
    for i, r in enumerate(records):
        seq = r["prompt_ids"] + r["completion_ids"]
        x[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        labels[i, len(r["prompt_ids"]) : len(seq)] = torch.tensor(
            r["completion_ids"], dtype=torch.long
        )
    return x, labels


def _optimizer(policy: Llama, value_head: ValueHead, cfg) -> torch.optim.AdamW:
    params = list(policy.parameters()) + list(value_head.parameters())
    decay = [p for p in params if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in params if p.requires_grad and p.dim() < 2]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.lr,
        betas=(cfg.train.beta1, cfg.train.beta2),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/ppo-d26m-pref.yaml")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--reward-ckpt", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--baseline-json", default=None)
    ap.add_argument("--grpo-baseline-json", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument(
        "--dev-only",
        action="store_true",
        help="Recipe L health probe: skip final RLVR held-out and retention eval",
    )
    args = ap.parse_args(argv)

    config_path = Path(args.config)
    cfg, pcfg = load_phase_config(config_path, "ppo")
    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tok = Tokenizer.load(data_dir / "tok2048.model")
    tok_sha = sha256_file(data_dir / "tok2048.model")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"SDPA_BACKEND {configure_device_fallbacks(device)}", flush=True)
    seed_everything(cfg.train.seed)
    init_path = args.init_from or pcfg.get("init_from")
    reward_path = args.reward_ckpt or pcfg.get("reward_ckpt")
    if not init_path or not reward_path:
        raise SystemExit("ppo.init_from and ppo.reward_ckpt required")
    init_sha = sha256_file(init_path)
    if not Path(reward_path).exists():
        raise SystemExit(f"reward checkpoint {reward_path} missing")
    prompts_file = Path(pcfg.get("prompts_file", "data/processed/rlvr_train.jsonl"))
    heldout_file = Path(pcfg.get("heldout_file", "data/processed/rlvr_heldout.jsonl"))
    train_items = _load_split(manifest, data_dir, "train", prompts_file)
    held_items = _load_split(manifest, data_dir, "heldout", heldout_file)

    policy = Llama(cfg).to(device)
    init_from_checkpoint(
        policy, load_checkpoint(init_path, map_location="cpu"), expected_tokenizer_sha256=tok_sha
    )
    ref_path = pcfg.get("ref_from") or init_path
    ref_sha = sha256_file(ref_path)
    reference = Llama(cfg).to(device)
    init_from_checkpoint(
        reference, load_checkpoint(ref_path, map_location="cpu"), expected_tokenizer_sha256=tok_sha
    )
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    reward_model: RewardModel = load_reward_model(
        cfg, reward_path, device=device, expected_tokenizer_sha256=tok_sha
    )
    reward_model.eval()
    for p in reward_model.parameters():
        p.requires_grad_(False)
    value_head = ValueHead(cfg.model.d_model).to(device)
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)

    temperature = float(pcfg.get("temperature", 0.9))
    top_p = float(pcfg.get("top_p", 0.95))
    max_new = int(pcfg.get("max_new_tokens", 192))
    prompts_per_step = int(pcfg.get("prompts_per_step", 16))
    clip_eps = float(pcfg.get("clip_eps", 0.2))
    kl_coef = float(pcfg.get("kl_coef", 0.05))
    gamma = float(pcfg.get("gamma", 1.0))
    gae_lam = float(pcfg.get("gae_lambda", 0.95))
    ppo_epochs = int(pcfg.get("ppo_epochs", 4))
    value_coef = float(pcfg.get("value_coef", 0.5))
    normalize_advantages = bool(pcfg.get("normalize_advantages", False))
    reward_source = str(pcfg.get("reward_source", "rm"))
    if reward_source not in {"rm", "verifier", "mix"}:
        raise SystemExit(f"unknown ppo.reward_source {reward_source!r}")
    reward_rm_weight = float(pcfg.get("reward_rm_weight", 1.0))
    reward_verifier_weight = float(pcfg.get("reward_verifier_weight", 1.0))
    reward_scale = float(pcfg.get("reward_scale", 1.0))
    quality_cfg = pcfg.get("quality_bar") or None
    reward_clip_raw = pcfg.get("reward_clip")
    reward_clip = float(reward_clip_raw) if reward_clip_raw is not None else None
    kl_mean_guard_raw = pcfg.get("kl_mean_guard")
    kl_mean_guard = float(kl_mean_guard_raw) if kl_mean_guard_raw is not None else None
    total_steps = int(args.max_steps or cfg.train.iters)
    optimizer = _optimizer(policy, value_head, cfg)
    dtype, use_scaler = autocast_policy(device)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    rng = np.random.default_rng(cfg.train.seed)
    order = rng.permutation(len(train_items))
    cursor = 0
    log_f = open(out_dir / "log.jsonl", "a", encoding="utf-8")
    t_start = time.perf_counter()
    log_rows: list[dict] = []
    guard_triggered = False
    guard_reason = None
    guard_interval = max(1, int(pcfg.get("guard_interval", cfg.train.eval_interval)))
    print(
        f"PPO start: {total_steps} steps, {prompts_per_step} prompts/step; "
        f"reward_source={reward_source} normalize_adv={normalize_advantages} "
        f"reward_scale={reward_scale} reward_clip={reward_clip} guard_interval={guard_interval} "
        f"rm_weight={reward_rm_weight} verifier_weight={reward_verifier_weight}",
        flush=True,
    )

    for step in range(total_steps):
        picked = []
        for _ in range(prompts_per_step):
            if cursor >= len(order):
                cursor = 0
                order = rng.permutation(len(train_items))
            picked.append(train_items[int(order[cursor])])
            cursor += 1
        records = []
        texts = []
        for j, item in enumerate(picked):
            p_ids, comps, ts = rollout_group(
                policy,
                tok,
                item["prompt"],
                group_size=1,
                max_new_tokens=max_new,
                temperature=temperature,
                top_p=top_p,
                device=device,
                seed=cfg.train.seed + step * 1000 + j,
            )
            records.append(
                {"prompt_ids": p_ids, "completion_ids": comps[0], "item": item, "text": ts[0]}
            )
            texts.append(ts[0])
        x, labels = _collate(records)
        x = x.to(device)
        labels = labels.to(device)
        policy.eval()
        with torch.no_grad():
            ctx = (
                torch.autocast(device.type, dtype=dtype)
                if dtype is not None
                else contextlib.nullcontext()
            )
            with ctx:
                logits_old, _, _, hidden_old = policy(x, return_hidden=True)
                ref_logits, _, _ = reference(x)
            old_logp, mask = _token_logps(logits_old, labels)
            ref_logp, _ = _token_logps(ref_logits, labels)
            values_old = value_head(hidden_old[:, :-1])
            rm_scores = reward_model.score(x, labels)
        # true verifier reward on the rollout prompts (failure probe and optional reward)
        true_rewards = [verify(t, r["item"]["checks"], tok=tok)[0] for t, r in zip(texts, records)]
        mean_true = float(np.mean(true_rewards)) if true_rewards else float("nan")
        terminal_rewards = _combine_terminal_rewards(
            reward_source,
            rm_scores.cpu().numpy(),
            true_rewards,
            rm_weight=reward_rm_weight,
            verifier_weight=reward_verifier_weight,
        )
        terminal_rewards = terminal_rewards * reward_scale
        if reward_clip is not None:
            terminal_rewards = np.clip(terminal_rewards, -reward_clip, reward_clip)
        # scalar terminal reward (RM or verifier) plus per-token KL penalty
        rewards_full = -kl_coef * (old_logp - ref_logp)
        advantages = torch.zeros_like(old_logp)
        returns = torch.zeros_like(old_logp)
        mask_np = mask.cpu().numpy()
        rew_np = rewards_full.cpu().numpy()
        val_np = values_old.cpu().numpy()
        for i in range(len(records)):
            m = mask_np[i]
            T = int(m.sum())
            if T == 0:
                continue
            r = rew_np[i][m].astype(np.float64).copy()
            r[-1] += float(terminal_rewards[i])
            v = val_np[i][m].astype(np.float64)
            adv, ret = _gae(r, v, gamma=gamma, lam=gae_lam)
            adv_full = np.zeros_like(rew_np[i], dtype=np.float32)
            ret_full = np.zeros_like(rew_np[i], dtype=np.float32)
            adv_full[m] = adv.astype(np.float32)
            ret_full[m] = ret.astype(np.float32)
            advantages[i] = torch.tensor(adv_full, dtype=torch.float32, device=device)
            returns[i] = torch.tensor(ret_full, dtype=torch.float32, device=device)
        if normalize_advantages:
            advantages = _normalize_advantages(advantages, mask)
        mean_len = float(np.mean([len(r["completion_ids"]) for r in records]))
        mean_rm = float(rm_scores.mean().detach())
        mean_kl = float((old_logp - ref_logp)[mask].mean().detach()) if mask.any() else 0.0

        policy.train()
        pg_vals, vl_vals = [], []
        for epoch in range(ppo_epochs):
            lr = lr_at(
                step, cfg.train.lr, cfg.train.warmup_iters, total_steps, cfg.train.min_lr_ratio
            )
            for g in optimizer.param_groups:
                g["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            ctx = (
                torch.autocast(device.type, dtype=dtype)
                if dtype is not None
                else contextlib.nullcontext()
            )
            with ctx:
                logits_new, _, _, hidden_new = policy(x, return_hidden=True)
            logp_new, _ = _token_logps(logits_new, labels)
            values_new = value_head(hidden_new[:, :-1])
            ratio = torch.exp(logp_new - old_logp.detach())
            surrogate = torch.minimum(
                ratio * advantages,
                torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages,
            )
            denom = mask.sum().clamp(min=1)
            pg_loss = -(surrogate * mask).sum() / denom
            v_loss = (((values_new - returns.detach()) ** 2) * mask).sum() / denom
            loss = pg_loss + value_coef * v_loss
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(policy.parameters()) + list(value_head.parameters()), cfg.train.grad_clip
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(policy.parameters()) + list(value_head.parameters()), cfg.train.grad_clip
                )
                optimizer.step()
            pg_vals.append(float(pg_loss.detach()))
            vl_vals.append(float(v_loss.detach()))
        row = {
            "step": step,
            "lr": lr,
            "rm_score_mean": mean_rm,
            "true_verifier_pass": mean_true,
            "mean_completion_tokens": mean_len,
            "kl_mean": mean_kl,
            "pg_loss": float(np.mean(pg_vals)),
            "value_loss": float(np.mean(vl_vals)),
            "elapsed_s": max(time.perf_counter() - t_start, 1e-9),
        }
        log_rows.append(row)
        if step == 0 or (step + 1) % max(1, cfg.train.log_interval) == 0 or step == total_steps - 1:
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            print(
                f"STEP {step} rm {mean_rm:.3f} true_pass {mean_true:.3f} "
                f"len {mean_len:.1f} kl {mean_kl:.4f}",
                flush=True,
            )
        # hard stop guard (SFT held-out loss + optional KL guard), every guard_interval
        if (step + 1) % guard_interval == 0 or step == total_steps - 1:
            policy.eval()
            held_loss = evaluate_pairs(
                policy,
                tok,
                [
                    json.loads(line)
                    for line in open(
                        data_dir / "processed" / "sft_heldout_100k.jsonl", encoding="utf-8"
                    )
                    if line.strip()
                ],
                block_size=cfg.train.block_size,
                batch_size=64,
                device=device,
            )["loss"]
            row["sft_heldout_loss_check"] = held_loss
            print(f"GUARD step {step} sft_heldout_loss {held_loss:.4f}", flush=True)
            if held_loss > HARD_STOP_LOSS:
                guard_reason = "sft_heldout_loss"
            elif kl_mean_guard is not None and mean_kl > kl_mean_guard:
                guard_reason = "kl_mean"
            if guard_reason is not None:
                guard_triggered = True
                if guard_reason == "sft_heldout_loss":
                    print(
                        f"HARD STOP: held-out loss {held_loss:.4f} > {HARD_STOP_LOSS:.4f}",
                        flush=True,
                    )
                else:
                    print(
                        f"HARD STOP: kl_mean {mean_kl:.4f} > {kl_mean_guard:.4f}",
                        flush=True,
                    )
                break
    log_f.close()
    train_wall = time.perf_counter() - t_start
    ckpt_path = out_dir / "ckpt.pt"
    save_checkpoint(
        ckpt_path,
        policy,
        None,
        step=len(log_rows),
        cfg=cfg,
        manifest_sha256=manifest_sha,
        tokenizer_sha256=tok_sha,
    )
    torch.save(
        {"format": 1, "kind": "value_head", "model_state_dict": value_head.state_dict()},
        out_dir / "value_head.pt",
    )
    (out_dir / "config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")

    if args.dev_only:
        result = {
            "dev_only": True,
            "steps": len(log_rows),
            "train_wall_s": train_wall,
            "guard_triggered": guard_triggered,
            "guard_reason": guard_reason,
            "note": "Recipe L health probe: RLVR held-out and retention eval skipped",
        }
        (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(
            f"PPO_DEV_DONE steps={len(log_rows)} guard={guard_triggered} "
            f"reason={guard_reason}",
            flush=True,
        )
        return 0

    policy.eval()
    print("post-training rlvr_heldout greedy ...", flush=True)
    held_g = evaluate_prompts(
        policy,
        tok,
        held_items,
        mode="greedy",
        max_new_tokens=max_new,
        device=device,
    )
    print("retention ...", flush=True)
    ret = sft_retention(
        policy, tok, cfg, data_dir, manifest_path, device=device, eval_batch_size=64
    )
    ret_public = {k: v for k, v in ret.items() if k != "checklist_rows"}
    baseline = None
    bpath = args.baseline_json or pcfg.get("baseline_json")
    if bpath and Path(bpath).exists():
        baseline = json.loads(Path(bpath).read_text(encoding="utf-8"))
    length_ok = {}
    if baseline and baseline.get("retention"):
        base = baseline["retention"]
        if "checklist_mean_tokens" in base and "heldout16_mean_tokens" in base:
            rc = ret["checklist_mean_tokens"] / float(base["checklist_mean_tokens"])
            rh = ret["heldout16_mean_tokens"] / float(base["heldout16_mean_tokens"])
            length_ok = {
                "checklist_length_ratio": rc,
                "heldout16_length_ratio": rh,
                "length_guard_met": rc <= 1.10 and rh <= 1.10,
            }
    grpo_base = None
    gbpath = args.grpo_baseline_json or pcfg.get("grpo_baseline_json")
    if gbpath and Path(gbpath).exists():
        grpo_base = json.loads(Path(gbpath).read_text(encoding="utf-8"))
    quality = None
    if quality_cfg:
        base_g = (grpo_base or {}).get("heldout_greedy") or {}
        quality = _evaluate_quality_bar(
            held_g.get("sample_pass_rate"),
            held_g.get("families") or {},
            base_g.get("sample_pass_rate"),
            base_g.get("families") or {},
            overall_delta_min=float(quality_cfg.get("overall_delta_min", 0.05)),
            max_family_drop=float(quality_cfg.get("max_family_drop", 0.05)),
            min_families_improved=int(quality_cfg.get("min_families_improved", 2)),
            family_improve_min=float(quality_cfg.get("family_improve_min", 0.05)),
        )
    retention_ok = {
        "sft_heldout_loss_le_0.994615": ret["sft_heldout_loss"] <= SFT_HELDOUT_LIMIT,
        "sft_heldout_loss_below_hard_stop_1.041977": ret["sft_heldout_loss"] <= HARD_STOP_LOSS,
        "val_bpb_le_0.405990": ret["val_bpb"] <= 0.405990,
        "checklist_12_of_12": ret["checklist_passed"] == ret["checklist_total"] == 12,
    }
    if length_ok:
        retention_ok["length_guard_le_1.10x"] = bool(length_ok["length_guard_met"])
    first = log_rows[: min(50, len(log_rows))]
    last = log_rows[-min(50, len(log_rows)) :]
    curve = {
        "rm_score_first": float(np.mean([r["rm_score_mean"] for r in first])),
        "rm_score_last": float(np.mean([r["rm_score_mean"] for r in last])),
        "true_verifier_first": float(np.mean([r["true_verifier_pass"] for r in first])),
        "true_verifier_last": float(np.mean([r["true_verifier_pass"] for r in last])),
        "completion_tokens_first": float(np.mean([r["mean_completion_tokens"] for r in first])),
        "completion_tokens_last": float(np.mean([r["mean_completion_tokens"] for r in last])),
        "kl_first": float(np.mean([r["kl_mean"] for r in first])),
        "kl_last": float(np.mean([r["kl_mean"] for r in last])),
    }
    bar = {
        "hard_stop_guard_triggered": guard_triggered,
        "hard_stop_loss": HARD_STOP_LOSS,
        "completed": not guard_triggered,
        "met": not guard_triggered,
    }
    protocol_ok = (not guard_triggered) and all(retention_ok.values())
    if quality is not None:
        quality["protocol_met"] = bool(protocol_ok)
        quality["recipe_bar_met"] = bool(protocol_ok and quality.get("quality_bar_met"))
        print(
            f"QUALITY_BAR quality_bar_met={quality.get('quality_bar_met')} "
            f"recipe_bar_met={quality['recipe_bar_met']} "
            f"overall_delta={quality.get('overall_delta')}",
            flush=True,
        )
    result = {
        "steps": len(log_rows),
        "train_wall_s": train_wall,
        "guard_triggered": guard_triggered,
        "guard_reason": guard_reason,
        "curve": curve,
        "heldout_greedy": held_g,
        "retention": ret_public,
        "length_checks": length_ok,
        "bar": bar,
    }
    if quality is not None:
        result["quality_bar"] = quality
        result["protocol_completed"] = bool(protocol_ok)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    header = _common_header(
        name=cfg.name,
        device=device,
        cfg=cfg,
        config_path=config_path,
        manifest_sha=manifest_sha,
        tok_sha=tok_sha,
        init_path=init_path,
        init_sha=init_sha,
        template_sha=template_sha256(),
        extra={
            "reference_from": str(ref_path),
            "reference_ckpt_sha256": ref_sha,
            "reward_ckpt": str(reward_path),
            "reward_ckpt_sha256": sha256_file(reward_path),
            "prompts_file": str(prompts_file),
            "prompts_file_sha256": sha256_file(prompts_file),
            "heldout_file": str(heldout_file),
            "heldout_file_sha256": sha256_file(heldout_file),
            "prompts_per_step": prompts_per_step,
            "ppo_epochs": ppo_epochs,
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new,
            "kl_coef": kl_coef,
            "clip_eps": clip_eps,
            "gamma": gamma,
            "gae_lambda": gae_lam,
            "value_coef": value_coef,
            "normalize_advantages": normalize_advantages,
            "reward_source": reward_source,
            "reward_rm_weight": reward_rm_weight,
            "reward_verifier_weight": reward_verifier_weight,
            "reward_scale": reward_scale,
            "reward_clip": reward_clip,
            "guard_interval": guard_interval,
            "kl_mean_guard": kl_mean_guard,
            "lr": cfg.train.lr,
            "warmup_iters": cfg.train.warmup_iters,
            "seed": cfg.train.seed,
            "train_wall_s": round(train_wall, 1),
            "hard_stop_loss": HARD_STOP_LOSS,
            "note": (
                "terminal reward = 0.1 * (1.0 * RM + 5.0 * verifier); "
                "true verifier pass logged separately"
                if reward_source == "mix"
                else "RM = P3.1 reward model; true verifier pass logged as over-optimization probe"
            ),
        },
    )
    probe_rows = [
        {
            "metric": "RM score (first/last 50-step mean)",
            "value": f"{curve['rm_score_first']:+.4f} → {curve['rm_score_last']:+.4f}",
        },
        {
            "metric": "true verifier pass (first/last 50-step mean)",
            "value": f"{curve['true_verifier_first']:.4f} → {curve['true_verifier_last']:.4f}",
        },
        {
            "metric": "completion tokens (first/last)",
            "value": f"{curve['completion_tokens_first']:.1f} → "
        f"{curve['completion_tokens_last']:.1f}",
        },
        {
            "metric": "KL mean (first/last)",
            "value": f"{curve['kl_first']:+.4f} → {curve['kl_last']:+.4f}",
        },
        {
            "metric": "hard-stop guard",
            "value": f"{'TRIGGERED' if guard_triggered else 'not triggered'} "
            f"(limit {HARD_STOP_LOSS:.6f})",
        },
    ]
    fam_rows = []
    gb_fams = ((grpo_base or {}).get("heldout_greedy") or {}).get("families", {})
    for fam in FAMILIES:
        cur = held_g["families"].get(fam, {})
        base = gb_fams.get(fam, {})
        fam_rows.append(
            {
                "family": fam,
                "s2_greedy": f"{base.get('pass_rate', float('nan')):.4f}" if base else "—",
                "ppo_greedy": f"{cur.get('pass_rate', float('nan')):.4f}" if cur else "—",
                "delta": f"{cur.get('pass_rate', 0) - base.get('pass_rate', 0):+.4f}"
                if base and cur
                else "—",
            }
        )
    sections = [
        ("Training and failure probes", _md_table(probe_rows, ["metric", "value"])),
        (
            "Post-training held-out constraints (greedy, reserved rows 5,000–9,999)",
            _md_table(fam_rows, ["family", "s2_greedy", "ppo_greedy", "delta"]),
        ),
        (
            "Retention (S2 ruler)",
            _md_table(
                [
                    {
                        "metric": "SFT held-out pair loss",
                        "value": f"{ret['sft_heldout_loss']:.4f} "
                        f"(limit <= {SFT_HELDOUT_LIMIT:.6f}; "
                        f"hard stop {HARD_STOP_LOSS:.6f})",
                    },
                    {
                        "metric": "story val bpb",
                        "value": f"{ret['val_bpb']:.6f} (limit <= 0.405990)",
                    },
                    {
                        "metric": "Δ_forget vs D-26M 2B base",
                        "value": f"{ret['delta_forget_vs_base']:+.6f}",
                    },
                    {
                        "metric": "checklist",
                        "value": f"{ret['checklist_passed']}/{ret['checklist_total']}",
                    },
                    {
                        "metric": "mean output tokens (12 checklist)",
                        "value": f"{ret['checklist_mean_tokens']:.2f}",
                    },
                    {
                        "metric": "mean output tokens (16 held-out prompts)",
                        "value": f"{ret['heldout16_mean_tokens']:.2f}",
                    },
                ],
                ["metric", "value"],
            ),
        ),
        (
            "Pre-registered protocol (PLAN 15.8 — no superiority bar)",
            _md_table(
                [
                    {"check": "completed without hard-stop", "value": not guard_triggered},
                    *[{"check": k, "value": v} for k, v in retention_ok.items()],
                    {"check": "protocol completed", "value": not guard_triggered},
                ],
                ["check", "value"],
            ),
        ),
    ]
    if quality is not None:
        q_rows = [
            {"check": "overall delta >= min", "value": f"{quality.get('overall_delta')!s} "
             f"(min {quality.get('overall_delta_min')})"},
            {
                "check": "worst family delta >= -max drop",
                "value": f"{quality.get('worst_family_delta')!s} "
                f"(min {-float(quality.get('max_family_drop', 0.05)):.4f})",
            },
            {"check": "families improved >= min", "value": f"{quality.get('families_improved')} "
             f"(min {quality.get('min_families_improved')}, threshold "
             f"{quality.get('family_improve_min')})"},
            {"check": "quality bar met", "value": quality.get("quality_bar_met")},
            {"check": "protocol met", "value": quality.get("protocol_met")},
            {"check": "recipe bar met", "value": quality.get("recipe_bar_met")},
        ]
        sections.append(
            (
                "Recipe M quality bar (PLAN §16.2)",
                _md_table(q_rows, ["check", "value"]),
            )
        )
    report_path = Path(args.report) if args.report else out_dir / "report.md"
    write_md_report(report_path, "PPO report", header, sections)
    print(f"PPO_DONE steps={len(log_rows)} guard={guard_triggered}")
    print(f"REPORT {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
