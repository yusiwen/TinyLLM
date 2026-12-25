"""Phase 3 GRPO + programmatic verifier arm (PLAN section 15.7).

Policy starts from S2; reference is a frozen copy of S2. Each step rolls out G=8
samples for each of 8 prompts (G copies of one prompt -> equal prompt length, no
padding), scores them with the deterministic verifier (binary: all checks pass),
forms group-normalised advantages (exactly zero for flat groups), and updates with
a PPO-clipped surrogate plus a k3 KL penalty to the reference.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tinyllm.anchor import SFTAnchor, load_dev_baseline, validate_sft_file
from tinyllm.lr import lr_at
from tinyllm.model import Llama
from tinyllm.reward import (
    _common_header,
    _manifest_entry,
    _md_table,
    load_pairs,
    load_phase_config,
    sft_retention,
    write_md_report,
)
from tinyllm.sft import evaluate_pairs, prompt_ids, template_sha256
from tinyllm.tokenizer import EOS_ID, Tokenizer, sha256_file
from tinyllm.train import (
    autocast_policy,
    build_optimizer,
    configure_device_fallbacks,
    init_from_checkpoint,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)
from tinyllm.verify import verify

SFT_HELDOUT_LIMIT = 0.994615
FAMILIES = ("subject", "two_subjects", "target_word", "three_sentences")


def rollout_group(
    model: Llama,
    tok: Tokenizer,
    question: str,
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float | None,
    device: torch.device,
    seed: int,
) -> tuple[list[int], list[list[int]], list[str]]:
    """Roll out `group_size` copies of the same prompt; truncate each at first EOS."""
    p = prompt_ids(tok, question)
    if len(p) + max_new_tokens > model.cfg.max_seq_len:
        raise ValueError(f"prompt {len(p)} + max_new {max_new_tokens} > max_seq_len")
    x = torch.tensor([p] * group_size, dtype=torch.long, device=device)
    ids = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        use_cache=True,
        eos_id=EOS_ID,
    )
    completions: list[list[int]] = []
    texts: list[str] = []
    for row in range(group_size):
        new = ids[row, len(p) :].tolist()
        if EOS_ID in new:
            new = new[: new.index(EOS_ID) + 1]
        if not new:
            new = [EOS_ID]
        completions.append(new)
        texts.append(tok.decode([i for i in new if i != EOS_ID]).strip())
    return p, completions, texts


def _score_text(tok: Tokenizer, text: str, checks: dict) -> tuple[float, dict]:
    return verify(text, checks, tok=tok)


def group_advantages(rewards) -> np.ndarray:
    """Group-normalised advantage; a flat group (std == 0) gives exactly zero."""
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.std() == 0:
        return np.zeros_like(arr)
    return (arr - arr.mean()) / (arr.std() + 1e-4)


@torch.no_grad()
def evaluate_prompts(
    model: Llama,
    tok: Tokenizer,
    items: list[dict],
    *,
    mode: str = "greedy",
    group_size: int = 8,
    max_new_tokens: int = 192,
    temperature: float = 0.9,
    top_p: float = 0.95,
    seed: int = 1234,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Evaluate prompts; mode=greedy (1 sample) or sampled (G samples per prompt)."""
    model.eval()
    by_family: dict[str, dict] = defaultdict(
        lambda: {
            "prompts": 0,
            "samples": 0,
            "passed": 0,
            "sample_pass": 0,
            "flat_groups": 0,
            "group_var_sum": 0.0,
            "any_pass": 0,
            "all_pass": 0,
        }
    )
    n = group_size if mode == "sampled" else 1
    for idx, item in enumerate(items):
        fam = item["family"]
        p, completions, texts = rollout_group(
            model,
            tok,
            item["prompt"],
            group_size=n,
            max_new_tokens=max_new_tokens,
            temperature=(0.0 if mode == "greedy" else temperature),
            top_p=(None if mode == "greedy" else top_p),
            device=device,
            seed=seed + idx,
        )
        rewards = []
        for text in texts:
            score, _ = _score_text(tok, text, item["checks"])
            rewards.append(score)
        st = by_family[fam]
        st["prompts"] += 1
        st["samples"] += n
        st["sample_pass"] += int(sum(rewards))
        st["any_pass"] += int(any(r > 0 for r in rewards))
        st["all_pass"] += int(all(r > 0 for r in rewards))
        if mode == "greedy":
            st["passed"] += int(rewards[0] > 0)
        else:
            arr = np.asarray(rewards, dtype=np.float64)
            if arr.std() == 0:
                st["flat_groups"] += 1
            st["group_var_sum"] += float(arr.var())
    families = {}
    for fam, st in by_family.items():
        families[fam] = {
            "prompts": st["prompts"],
            "samples": st["samples"],
            "pass_rate": st["passed"] / st["prompts"]
            if mode == "greedy"
            else st["sample_pass"] / st["samples"],
            "sample_pass_rate": st["sample_pass"] / st["samples"],
            "any_pass_rate": st["any_pass"] / st["prompts"],
            "all_pass_rate": st["all_pass"] / st["prompts"],
            "flat_group_fraction": st["flat_groups"] / st["prompts"],
            "mean_group_variance": st["group_var_sum"] / st["prompts"],
        }
    total_prompts = sum(v["prompts"] for v in families.values())
    total_samples = sum(v["samples"] for v in families.values())
    total_pass = sum(v["sample_pass_rate"] * v["samples"] for v in families.values())
    out = {
        "mode": mode,
        "group_size": n,
        "prompts": total_prompts,
        "samples": total_samples,
        "sample_pass_rate": total_pass / total_samples if total_samples else float("nan"),
        "families": families,
    }
    if mode == "greedy":
        out["pass_rate"] = (
            sum(v["pass_rate"] * v["prompts"] for v in families.values()) / total_prompts
        )
    return out


def _build_loss_batch(records: list[dict], *, pad_id: int):
    """Right-pad prompt+completion sequences; labels -1 on prompt/pad."""
    max_len = max(len(r["prompt_ids"]) + len(r["completion_ids"]) for r in records)
    n = len(records)
    x = torch.full((n, max_len), pad_id, dtype=torch.long)
    labels = torch.full((n, max_len), -1, dtype=torch.long)
    prompt_len_each = []
    for i, r in enumerate(records):
        seq = r["prompt_ids"] + r["completion_ids"]
        x[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        labels[i, len(r["prompt_ids"]) : len(seq)] = torch.tensor(
            r["completion_ids"], dtype=torch.long
        )
        prompt_len_each.append(len(r["prompt_ids"]))
    return x, labels, prompt_len_each


def _token_logps(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Log-prob of target token at each position, shape [B, T-1]; masked positions 0."""
    logits = logits[:, :-1].float()
    targets = labels[:, 1:].long()
    mask = targets != -1
    logp = F.log_softmax(logits, dim=-1).gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return logp, mask


def _grpo_loss(
    policy: Llama,
    reference: Llama,
    x: torch.Tensor,
    labels: torch.Tensor,
    advantages: torch.Tensor,
    *,
    kl_coef: float,
    clip_eps: float,
    dtype: torch.dtype | None,
    device: torch.device,
) -> tuple[torch.Tensor, dict]:
    ctx = (
        torch.autocast(device.type, dtype=dtype) if dtype is not None else contextlib.nullcontext()
    )
    with ctx:
        logits, _, _ = policy(x)
    logp, mask = _token_logps(logits, labels)
    with torch.no_grad():
        ref_ctx = (
            torch.autocast(device.type, dtype=dtype)
            if dtype is not None
            else contextlib.nullcontext()
        )
        with ref_ctx:
            ref_logits, _, _ = reference(x)
        ref_logp, _ = _token_logps(ref_logits, labels)
    old_logp = logp.detach()
    adv = advantages.unsqueeze(1).expand_as(logp)
    ratio = torch.exp(logp - old_logp)
    surrogate = torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
    denom = mask.sum().clamp(min=1)
    pg_loss = -(surrogate * mask).sum() / denom
    delta = ref_logp - logp
    kl = (torch.exp(delta) - delta - 1.0) * mask
    kl_mean = kl.sum() / denom
    loss = pg_loss + kl_coef * kl_mean
    stats = {
        "pg_loss": float(pg_loss.detach()),
        "kl": float(kl_mean.detach()),
        "clip_frac": float(((ratio.detach() - 1.0).abs() > clip_eps).float().mean()),
        "tokens": int(denom),
    }
    return loss, stats


def train_grpo(
    policy: Llama,
    reference: Llama,
    tok: Tokenizer,
    cfg,
    gcfg: dict,
    train_items: list[dict],
    *,
    device: torch.device,
    out_dir: Path,
    max_steps: int | None = None,
    anchor: SFTAnchor | None = None,
    anchor_weight: float = 0.0,
) -> dict:
    optimizer = build_optimizer(policy, cfg)
    total_steps = int(max_steps or cfg.train.iters)
    group_size = int(gcfg.get("group_size", 8))
    prompts_per_step = int(gcfg.get("prompts_per_step", 8))
    temperature = float(gcfg.get("temperature", 0.9))
    top_p = float(gcfg.get("top_p", 0.95))
    max_new = int(gcfg.get("max_new_tokens", 192))
    kl_coef = float(gcfg.get("kl_coef", 0.05))
    clip_eps = float(gcfg.get("clip_eps", 0.2))
    rng = np.random.default_rng(cfg.train.seed)
    order = rng.permutation(len(train_items))
    dtype, use_scaler = autocast_policy(device)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    log_f = open(out_dir / "log.jsonl", "a", encoding="utf-8")
    losses: list[float] = []
    reward_hist: list[float] = []
    flat_hist: list[float] = []
    t_start = time.perf_counter()
    cursor = 0
    for step in range(total_steps):
        picked = []
        for _ in range(prompts_per_step):
            if cursor >= len(order):
                cursor = 0
                order = rng.permutation(len(train_items))
            picked.append(train_items[int(order[cursor])])
            cursor += 1
        records: list[dict] = []
        step_rewards: list[float] = []
        flat_groups = 0
        for j, item in enumerate(picked):
            p_ids, comps, texts = rollout_group(
                policy,
                tok,
                item["prompt"],
                group_size=group_size,
                max_new_tokens=max_new,
                temperature=temperature,
                top_p=top_p,
                device=device,
                seed=cfg.train.seed + step * 1000 + j,
            )
            rewards = np.asarray(
                [_score_text(tok, text, item["checks"])[0] for text in texts],
                dtype=np.float64,
            )
            step_rewards.extend(rewards.tolist())
            if rewards.std() == 0:
                flat_groups += 1
                continue
            adv = group_advantages(rewards)
            for c_ids, r, a in zip(comps, rewards, adv):
                if abs(a) < 1e-12:
                    continue
                records.append(
                    {
                        "prompt_ids": p_ids,
                        "completion_ids": c_ids,
                        "reward": float(r),
                        "advantage": float(a),
                    }
                )
        flat_frac = flat_groups / prompts_per_step
        flat_hist.append(flat_frac)
        mean_reward = float(np.mean(step_rewards)) if step_rewards else float("nan")
        reward_hist.append(mean_reward)
        stats = {"pg_loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "tokens": 0}
        loss_val = 0.0
        grad_norm = 0.0
        anchor_loss_val = None
        if records:
            x, labels, _ = _build_loss_batch(records, pad_id=0)
            x = x.to(device)
            labels = labels.to(device)
            adv = torch.tensor(
                [r["advantage"] for r in records], dtype=torch.float32, device=device
            )
            lr = lr_at(
                step, cfg.train.lr, cfg.train.warmup_iters, total_steps, cfg.train.min_lr_ratio
            )
            for g in optimizer.param_groups:
                g["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss, stats = _grpo_loss(
                policy,
                reference,
                x,
                labels,
                adv,
                kl_coef=kl_coef,
                clip_eps=clip_eps,
                dtype=dtype,
                device=device,
            )
            anchor_loss_val = None
            if anchor is not None:
                ax, al = anchor.next_batch(device)
                actx = (
                    torch.autocast(device.type, dtype=dtype)
                    if dtype is not None
                    else contextlib.nullcontext()
                )
                with actx:
                    _, anchor_loss, _ = policy(ax, labels=al)
                anchor_loss_val = float(anchor_loss.detach())
                loss = loss + anchor_weight * anchor_loss.float()
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.train.grad_clip)
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.train.grad_clip)
                )
                optimizer.step()
            loss_val = float(loss.detach())
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"non-finite GRPO loss at step {step}")
            losses.append(loss_val)
        else:
            lr = lr_at(
                step, cfg.train.lr, cfg.train.warmup_iters, total_steps, cfg.train.min_lr_ratio
            )
        row = {
            "step": step,
            "lr": lr,
            "loss": loss_val,
            "mean_reward": mean_reward,
            "flat_group_fraction": flat_frac,
            "used_completions": len(records),
            "flat_groups": flat_groups,
            "completion_tokens": int(stats["tokens"]),
            "kl": stats["kl"],
            "pg_loss": stats["pg_loss"],
            "clip_frac": stats["clip_frac"],
            "anchor_loss": anchor_loss_val,
            "anchor_weight": anchor_weight,
            "grad_norm": grad_norm,
        }
        if step == 0 or (step + 1) % max(1, cfg.train.log_interval) == 0 or step == total_steps - 1:
            row["elapsed_s"] = max(time.perf_counter() - t_start, 1e-9)
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            print(
                f"STEP {step} reward {mean_reward:.3f} flat {flat_frac:.2f} "
                f"used {len(records)} loss {loss_val:.4f}",
                flush=True,
            )
    log_f.close()
    return {
        "steps": total_steps,
        "steps_with_gradient": sum(1 for x in losses),
        "loss_mean": float(np.mean(losses)) if losses else 0.0,
        "final_loss": losses[-1] if losses else 0.0,
        "mean_reward_mean": float(np.mean(reward_hist)) if reward_hist else float("nan"),
        "flat_group_fraction_mean": float(np.mean(flat_hist)) if flat_hist else float("nan"),
        "train_wall_s": time.perf_counter() - t_start,
    }


def _load_split(manifest: dict, data_dir: Path, split: str, want_file: Path) -> list[dict]:
    info = _manifest_entry(manifest, "rlvr", split, want_file)
    if info is None or sha256_file(want_file) != info["sha256"]:
        raise SystemExit(f"{want_file}: missing/incorrect manifest rlvr record")
    return load_pairs(want_file)


def _family_deltas(cur: dict, base: dict) -> dict:
    out = {}
    for fam in FAMILIES:
        if fam in cur.get("families", {}) and fam in base.get("families", {}):
            c = cur["families"][fam]["pass_rate"]
            b = base["families"][fam]["pass_rate"]
            out[fam] = {"baseline": b, "policy": c, "delta": c - b}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/grpo-d26m-rlvr.yaml")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--baseline-json", default=None)
    ap.add_argument(
        "--dev-baseline-json", default="runs/2026-12-25-recipeB-baselines/dev_baseline.json"
    )
    ap.add_argument("--out-json", default=None)
    ap.add_argument(
        "--dev-only",
        action="store_true",
        help="Recipe B tuning mode: train on train, report dev target + SFT dev loss only",
    )
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument(
        "--timing-only",
        action="store_true",
        help="run training steps only and print wall time (no eval/report)",
    )
    ap.add_argument(
        "--baseline-only",
        action="store_true",
        help="record S2 dev greedy+sampled and heldout greedy pass rates",
    )
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--split", default="dev", choices=["dev", "heldout"])
    ap.add_argument("--mode", default="greedy", choices=["greedy", "sampled"])
    args = ap.parse_args(argv)

    config_path = Path(args.config)
    cfg, gcfg = load_phase_config(config_path, "grpo")
    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tok = Tokenizer.load(data_dir / "tok2048.model")
    tok_sha = sha256_file(data_dir / "tok2048.model")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    files = {
        "train": Path(gcfg["train_file"]),
        "dev": Path(gcfg["dev_file"]),
        "heldout": Path(gcfg["heldout_file"]),
    }
    for split, f in files.items():
        if args.dev_only and split == "heldout":
            continue
        if not f.exists():
            raise SystemExit(f"{f} missing: run scripts/build_rl_data.py")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"SDPA_BACKEND {configure_device_fallbacks(device)}", flush=True)
    seed_everything(cfg.train.seed)
    init_path = args.init_from or gcfg.get("init_from")
    if not init_path:
        raise SystemExit("grpo.init_from required")
    init_sha = sha256_file(init_path)

    def load_policy() -> Llama:
        m = Llama(cfg).to(device)
        init_from_checkpoint(
            m, load_checkpoint(init_path, map_location="cpu"), expected_tokenizer_sha256=tok_sha
        )
        m.eval()
        return m

    if args.baseline_only:
        model = load_policy()
        dev = _load_split(manifest, data_dir, "dev", files["dev"])
        held = _load_split(manifest, data_dir, "heldout", files["heldout"])
        print(f"S2 baseline dev greedy ({len(dev)}) ...", flush=True)
        dev_g = evaluate_prompts(
            model,
            tok,
            dev,
            mode="greedy",
            max_new_tokens=int(gcfg["max_new_tokens"]),
            device=device,
        )
        print(f"S2 baseline dev sampled ({len(dev)} x {gcfg['group_size']}) ...", flush=True)
        dev_s = evaluate_prompts(
            model,
            tok,
            dev,
            mode="sampled",
            group_size=int(gcfg["group_size"]),
            max_new_tokens=int(gcfg["max_new_tokens"]),
            temperature=float(gcfg["temperature"]),
            top_p=float(gcfg["top_p"]),
            device=device,
        )
        print(f"S2 baseline heldout greedy ({len(held)}) ...", flush=True)
        held_g = evaluate_prompts(
            model,
            tok,
            held,
            mode="greedy",
            max_new_tokens=int(gcfg["max_new_tokens"]),
            device=device,
        )
        print("S2 baseline retention ...", flush=True)
        ret = sft_retention(
            model, tok, cfg, data_dir, manifest_path, device=device, eval_batch_size=64
        )
        out = {
            "checkpoint": init_path,
            "checkpoint_sha256": init_sha,
            "dev_greedy": dev_g,
            "dev_sampled": dev_s,
            "heldout_greedy": held_g,
            "retention": {k: v for k, v in ret.items() if k != "checklist_rows"},
        }
        out_path = (
            Path(args.out_json)
            if args.out_json
            else (Path(args.out_dir or "runs/phase3-baselines") / "grpo_baseline.json")
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "dev_greedy": {
                        f: round(v["pass_rate"], 4) for f, v in dev_g["families"].items()
                    },
                    "dev_sampled_sample_pass": {
                        f: round(v["sample_pass_rate"], 4) for f, v in dev_s["families"].items()
                    },
                    "dev_sampled_flat": {
                        f: round(v["flat_group_fraction"], 3) for f, v in dev_s["families"].items()
                    },
                    "heldout_greedy": {
                        f: round(v["pass_rate"], 4) for f, v in held_g["families"].items()
                    },
                },
                indent=2,
            )
        )
        return 0

    if args.eval_only:
        model = load_policy()
        split = args.split
        items = _load_split(manifest, data_dir, split, files[split])
        res = evaluate_prompts(
            model,
            tok,
            items,
            mode=args.mode,
            group_size=int(gcfg["group_size"]),
            max_new_tokens=int(gcfg["max_new_tokens"]),
            temperature=float(gcfg["temperature"]),
            top_p=float(gcfg["top_p"]),
            device=device,
        )
        out_path = (
            Path(args.out_json)
            if args.out_json
            else (Path(args.out_dir or "runs/phase3-eval") / f"{split}_{args.mode}.json")
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0

    train_items = _load_split(manifest, data_dir, "train", files["train"])
    held_items = (
        [] if args.dev_only else _load_split(manifest, data_dir, "heldout", files["heldout"])
    )
    dev_items = _load_split(manifest, data_dir, "dev", files["dev"])
    anchor_weight = float(gcfg.get("anchor_weight", 0.0) or 0.0)
    anchor_batch = int(gcfg.get("anchor_batch", 8))
    dev_ratio_limit = float(gcfg.get("dev_ratio_limit", 1.05))
    anchor_seed = int(gcfg.get("anchor_seed", cfg.train.seed))
    dev_sft_path = Path("data/processed/sft_dev_100k.jsonl")
    if not dev_sft_path.exists():
        raise SystemExit(f"{dev_sft_path} missing")
    dev_sft_info = validate_sft_file(manifest, "dev", dev_sft_path)
    if sha256_file(dev_sft_path) != dev_sft_info["sha256"]:
        raise SystemExit(f"{dev_sft_path}: sha256 differs from manifest")
    dev_sft_pairs = load_pairs(dev_sft_path)
    anchor_path = None
    anchor_sha = None
    anchor = None
    if anchor_weight > 0.0:
        anchor_path = Path(gcfg["anchor_file"])
        if not anchor_path.exists():
            raise SystemExit(f"{anchor_path} missing")
        ainfo = validate_sft_file(manifest, "train", anchor_path)
        anchor_sha = sha256_file(anchor_path)
        if anchor_sha != ainfo["sha256"]:
            raise SystemExit(f"{anchor_path}: sha256 differs from manifest")
        anchor = SFTAnchor(
            anchor_path,
            tok,
            block_size=cfg.train.block_size,
            batch_size=anchor_batch,
            seed=anchor_seed,
        )
        print(
            f"ANCHOR {anchor_path} pairs={len(anchor)} weight={anchor_weight} batch={anchor_batch}",
            flush=True,
        )
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)

    policy = Llama(cfg).to(device)
    init_from_checkpoint(
        policy, load_checkpoint(init_path, map_location="cpu"), expected_tokenizer_sha256=tok_sha
    )
    ref_path = gcfg.get("ref_from") or init_path
    ref_sha = sha256_file(ref_path)
    reference = Llama(cfg).to(device)
    init_from_checkpoint(
        reference, load_checkpoint(ref_path, map_location="cpu"), expected_tokenizer_sha256=tok_sha
    )
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    print(f"INIT_FROM {init_path} step=0 (policy); ref {ref_path}", flush=True)

    baseline = None
    if args.baseline_json:
        bpath = Path(args.baseline_json)
        if bpath.exists():
            baseline = json.loads(bpath.read_text(encoding="utf-8"))

    policy.train()
    stats = train_grpo(
        policy,
        reference,
        tok,
        cfg,
        gcfg,
        train_items,
        device=device,
        out_dir=out_dir,
        max_steps=args.max_steps,
        anchor=anchor,
        anchor_weight=anchor_weight,
    )
    if args.timing_only:
        print(
            f"GRPO_PROBE steps={stats['steps']} wall_s={stats['train_wall_s']:.1f} "
            f"steps_with_gradient={stats['steps_with_gradient']} "
            f"mean_reward={stats['mean_reward_mean']:.4f}"
        )
        return 0
    if args.dev_only:
        recipeb_dev_baseline = None
        dbp = Path(args.dev_baseline_json)
        if dbp.exists():
            recipeb_dev_baseline = load_dev_baseline(dbp)
        else:
            raise SystemExit(f"{dbp} missing: run scripts/diagnose_phase3.py first")
        policy.eval()
        dev_g = evaluate_prompts(
            policy,
            tok,
            dev_items,
            mode="greedy",
            max_new_tokens=int(gcfg["max_new_tokens"]),
            device=device,
        )
        dev_sft = evaluate_pairs(
            policy,
            tok,
            dev_sft_pairs,
            block_size=cfg.train.block_size,
            batch_size=64,
            device=device,
        )
        d_s2 = float(recipeb_dev_baseline["s2_dev_sft_pair_loss"])
        dev_ratio = dev_sft["loss"] / d_s2
        base_fams = (baseline or {}).get("dev_greedy", {}).get("families", {})
        active = ["subject", "two_subjects", "target_word"]
        if not all(f in base_fams for f in active):
            raise SystemExit("baseline JSON lacks dev_greedy families; pass --baseline-json")
        improved = [
            f
            for f in active
            if dev_g["families"].get(f, {}).get("pass_rate", 0.0)
            >= base_fams[f]["pass_rate"] + 0.10
        ]
        mean_active = float(
            np.mean([dev_g["families"].get(f, {}).get("pass_rate", 0.0) for f in active])
        )
        eligible_target = len(improved) >= 2
        eligible_ret = dev_ratio <= dev_ratio_limit
        eligible = bool(eligible_target and eligible_ret)
        result = {
            "mode": "dev-only",
            "steps": stats["steps"],
            "steps_with_gradient": stats["steps_with_gradient"],
            "train_wall_s": stats["train_wall_s"],
            "mean_reward_mean": stats["mean_reward_mean"],
            "flat_group_fraction_mean": stats["flat_group_fraction_mean"],
            "anchor_weight": anchor_weight,
            "anchor_file": str(anchor_path) if anchor_path else None,
            "anchor_file_sha256": anchor_sha,
            "anchor_batch": anchor_batch,
            "dev_greedy": dev_g,
            "dev_sft_loss": dev_sft["loss"],
            "dev_baseline_s2_loss": d_s2,
            "dev_sft_loss_ratio": dev_ratio,
            "dev_ratio_limit": dev_ratio_limit,
            "improved_families": improved,
            "mean_active_pass": mean_active,
            "eligible_target": eligible_target,
            "eligible_retention": eligible_ret,
            "eligible": eligible,
        }
        (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(
            "RECIPE_B_GRPO_DEV "
            + json.dumps(
                {
                    "mean_active_pass": mean_active,
                    "improved": improved,
                    "dev_sft_loss_ratio": dev_ratio,
                    "dev_ratio_limit": dev_ratio_limit,
                    "eligible": eligible,
                    "train_wall_s": stats["train_wall_s"],
                }
            ),
            flush=True,
        )
        return 0
    ckpt_path = out_dir / "ckpt.pt"
    save_checkpoint(
        ckpt_path,
        policy,
        None,
        step=stats["steps"],
        cfg=cfg,
        manifest_sha256=manifest_sha,
        tokenizer_sha256=tok_sha,
    )
    (out_dir / "config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    policy.eval()
    print("post-training heldout greedy ...", flush=True)
    held_g = evaluate_prompts(
        policy,
        tok,
        held_items,
        mode="greedy",
        max_new_tokens=int(gcfg["max_new_tokens"]),
        device=device,
    )
    print("post-training heldout sampled ...", flush=True)
    held_s = evaluate_prompts(
        policy,
        tok,
        held_items,
        mode="sampled",
        group_size=int(gcfg["group_size"]),
        max_new_tokens=int(gcfg["max_new_tokens"]),
        temperature=float(gcfg["temperature"]),
        top_p=float(gcfg["top_p"]),
        device=device,
    )
    print("post-training dev greedy ...", flush=True)
    dev_g = evaluate_prompts(
        policy,
        tok,
        dev_items,
        mode="greedy",
        max_new_tokens=int(gcfg["max_new_tokens"]),
        device=device,
    )
    print("retention ...", flush=True)
    ret = sft_retention(
        policy,
        tok,
        cfg,
        data_dir,
        manifest_path,
        device=device,
        eval_batch_size=64,
    )
    ret_public = {k: v for k, v in ret.items() if k != "checklist_rows"}
    deltas = {}
    if baseline and "heldout_greedy" in baseline:
        deltas = _family_deltas(held_g, baseline["heldout_greedy"])
    retention_ok = {
        "sft_heldout_loss_le_0.994615": ret["sft_heldout_loss"] <= SFT_HELDOUT_LIMIT,
        "val_bpb_le_0.405990": ret["val_bpb"] <= 0.405990,
        "checklist_12_of_12": ret["checklist_passed"] == ret["checklist_total"] == 12,
    }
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
            retention_ok["length_guard_le_1.10x"] = bool(length_ok["length_guard_met"])
    retention_ok["retention_met"] = all(retention_ok.values())
    bar_families = {}
    for fam, d in deltas.items():
        bar_families[fam] = {
            "baseline": d["baseline"],
            "policy": d["policy"],
            "delta": d["delta"],
            "up_ge_0.10": d["delta"] >= 0.10,
            "not_below_minus_0.05": d["delta"] >= -0.05,
        }
    up_count = sum(1 for v in bar_families.values() if v["up_ge_0.10"])
    bar = {
        "families": bar_families,
        "families_up_ge_0.10": up_count,
        "at_least_two_up": up_count >= 2,
        "none_below_minus_0.05": all(v["not_below_minus_0.05"] for v in bar_families.values())
        if bar_families
        else False,
        "retention": retention_ok,
        "met": bool(
            up_count >= 2
            and all(v["not_below_minus_0.05"] for v in bar_families.values())
            and retention_ok["retention_met"]
            and baseline is not None
        ),
    }
    dev_sft = evaluate_pairs(
        policy,
        tok,
        dev_sft_pairs,
        block_size=cfg.train.block_size,
        batch_size=64,
        device=device,
    )
    d_s2 = None
    dbp = Path(args.dev_baseline_json)
    if dbp.exists():
        d_s2 = float(load_dev_baseline(dbp)["s2_dev_sft_pair_loss"])
    dev_ratio = (dev_sft["loss"] / d_s2) if d_s2 else None
    result = {
        "train": stats,
        "dev_greedy": dev_g,
        "heldout_greedy": held_g,
        "heldout_sampled": held_s,
        "baseline_present": baseline is not None,
        "family_deltas": deltas,
        "retention": ret_public,
        "length_checks": length_ok,
        "bar": bar,
        "anchor_weight": anchor_weight,
        "anchor_file": str(anchor_path) if anchor_path else None,
        "anchor_file_sha256": anchor_sha,
        "anchor_batch": anchor_batch,
        "dev_sft_loss": dev_sft["loss"],
        "dev_baseline_s2_loss": d_s2,
        "dev_sft_loss_ratio": dev_ratio,
        "dev_ratio_limit": dev_ratio_limit,
    }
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
            "train_file": str(files["train"]),
            "train_file_sha256": sha256_file(files["train"]),
            "prompts": len(train_items),
            "dev_file": str(files["dev"]),
            "heldout_file": str(files["heldout"]),
            "heldout_file_sha256": sha256_file(files["heldout"]),
            "verifier_sha256": sha256_file(Path(__file__).resolve().parent / "verify.py"),
            "group_size": int(gcfg["group_size"]),
            "prompts_per_step": int(gcfg.get("prompts_per_step", 8)),
            "temperature": float(gcfg["temperature"]),
            "top_p": float(gcfg["top_p"]),
            "max_new_tokens": int(gcfg["max_new_tokens"]),
            "kl_coef": float(gcfg["kl_coef"]),
            "clip_eps": float(gcfg["clip_eps"]),
            "anchor_weight": anchor_weight,
            "anchor_file": str(anchor_path) if anchor_path else None,
            "anchor_file_sha256": anchor_sha,
            "anchor_batch": anchor_batch,
            "dev_sft_loss": round(dev_sft["loss"], 6),
            "dev_sft_loss_ratio": round(dev_ratio, 6) if dev_ratio else None,
            "lr": cfg.train.lr,
            "warmup_iters": cfg.train.warmup_iters,
            "seed": cfg.train.seed,
            "train_wall_s": round(stats["train_wall_s"], 1),
            "note": "constraint satisfaction, not truth; flat groups give zero advantage",
        },
    )
    fam_rows = []
    base_fams = (baseline or {}).get("heldout_greedy", {}).get("families", {})
    for fam in FAMILIES:
        cur = held_g["families"].get(fam, {})
        base = base_fams.get(fam, {})
        cur_s = held_s["families"].get(fam, {})
        fam_rows.append(
            {
                "family": fam,
                "base_greedy": f"{base.get('pass_rate', float('nan')):.4f}" if base else "—",
                "policy_greedy": f"{cur.get('pass_rate', float('nan')):.4f}" if cur else "—",
                "delta": f"{cur.get('pass_rate', 0) - base.get('pass_rate', 0):+.4f}"
                if base and cur
                else "—",
                "sample_pass": f"{cur_s.get('sample_pass_rate', float('nan')):.4f}"
                if cur_s
                else "—",
                "flat_frac_eval": f"{cur_s.get('flat_group_fraction', float('nan')):.3f}"
                if cur_s
                else "—",
            }
        )
    dev_g = (baseline or {}).get("dev_greedy", {}).get("families", {})
    dev_s = (baseline or {}).get("dev_sampled", {}).get("families", {})
    calibration_rows = []
    for fam in FAMILIES:
        dg = dev_g.get(fam, {})
        ds = dev_s.get(fam, {})
        hg = base_fams.get(fam, {})
        calibration_rows.append(
            {
                "split": "dev",
                "family": fam,
                "greedy": f"{dg.get('pass_rate', float('nan')):.4f}" if dg else "—",
                "sample_pass": f"{ds.get('sample_pass_rate', float('nan')):.4f}" if ds else "—",
                "flat_frac": f"{ds.get('flat_group_fraction', float('nan')):.3f}" if ds else "—",
                "mean_group_variance": f"{ds.get('mean_group_variance', float('nan')):.4f}"
                if ds
                else "—",
                "any_pass": f"{ds.get('any_pass_rate', float('nan')):.4f}" if ds else "—",
                "all_pass": f"{ds.get('all_pass_rate', float('nan')):.4f}" if ds else "—",
            }
        )
    for fam in FAMILIES:
        hg = base_fams.get(fam, {})
        calibration_rows.append(
            {
                "split": "held-out",
                "family": fam,
                "greedy": f"{hg.get('pass_rate', float('nan')):.4f}" if hg else "—",
                "sample_pass": "—",
                "flat_frac": "—",
                "mean_group_variance": "—",
                "any_pass": "—",
                "all_pass": "—",
            }
        )
    calibration_note = (
        "Dev greedy and dev sampled (G=8) calibrate group variance before any gradient "
        "step; held-out greedy is the baseline for the post-training bar. Calibration gate "
        "(PLAN 15.7): at least two families must have non-zero within-group variance under "
        "G=8."
    )
    sections = [
        (
            "Training",
            _md_table(
                [
                    {
                        "steps": stats["steps"],
                        "steps_with_gradient": stats["steps_with_gradient"],
                        "mean_reward": f"{stats['mean_reward_mean']:.4f}",
                        "flat_group_fraction": f"{stats['flat_group_fraction_mean']:.4f}",
                        "final_loss": f"{stats['final_loss']:.4f}",
                        "wall_s": f"{stats['train_wall_s']:.1f}",
                    }
                ],
                [
                    "steps",
                    "steps_with_gradient",
                    "mean_reward",
                    "flat_group_fraction",
                    "final_loss",
                    "wall_s",
                ],
            ),
        ),
        (
            "S2 baseline calibration",
            calibration_note
            + "\n\n"
            + _md_table(
                calibration_rows,
                [
                    "split",
                    "family",
                    "greedy",
                    "sample_pass",
                    "flat_frac",
                    "mean_group_variance",
                    "any_pass",
                    "all_pass",
                ],
            ),
        ),
        (
            "Post-training held-out (reserved rows 5,000–9,999)",
            _md_table(
                fam_rows,
                [
                    "family",
                    "base_greedy",
                    "policy_greedy",
                    "delta",
                    "sample_pass",
                    "flat_frac_eval",
                ],
            ),
        ),
        (
            "Retention (S2 ruler)",
            _md_table(
                [
                    {
                        "metric": "SFT held-out pair loss",
                        "value": f"{ret['sft_heldout_loss']:.4f} "
                        f"(limit <= {SFT_HELDOUT_LIMIT:.6f})",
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
            "Pre-registered bar (PLAN 15.4)",
            _md_table(
                [
                    {
                        "check": "at least 2 families +0.10",
                        "value": f"{bar['families_up_ge_0.10']} families",
                    },
                    {
                        "check": "no family > 0.05 below baseline",
                        "value": bar["none_below_minus_0.05"],
                    },
                    *[{"check": k, "value": v} for k, v in retention_ok.items()],
                    {"check": "BAR MET", "value": bar["met"]},
                ],
                ["check", "value"],
            ),
        ),
    ]
    report_path = Path(args.report) if args.report else out_dir / "report.md"
    write_md_report(report_path, "GRPO + verifier report", header, sections)
    print(f"GRPO_BAR {'met' if bar['met'] else 'not_met'} families_up={up_count}")
    print(f"REPORT {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
