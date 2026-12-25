"""Phase 3 DPO arm (PLAN section 15.6).

Policy starts from S2; reference is a frozen copy of S2. Objective over response-token
log-prob sums:

    L = -log sigmoid(beta * [(log pi_w - log pi_ref,w) - (log pi_l - log pi_ref,l)])

Reference log-probs are precomputed once with the frozen reference to save a forward
pass per step (recorded in the report). Retention is measured with the same ruler as
every Phase 3 arm (SFT held-out pair loss, story val bpb, checklist, length guard).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import time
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
    pair_example,
    pref_metrics,
    sft_retention,
    write_md_report,
)
from tinyllm.sft import epoch_batches, evaluate_pairs, template_sha256
from tinyllm.tokenizer import Tokenizer, sha256_file
from tinyllm.train import (
    autocast_policy,
    build_optimizer,
    configure_device_fallbacks,
    init_from_checkpoint,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)

SFT_HELDOUT_LIMIT = 0.994615


def _response_logp_sums(
    model: Llama, x: torch.Tensor, labels: torch.Tensor, *, with_grad: bool = True
) -> torch.Tensor:
    """Sum of log-probabilities of response tokens (labels != -1) per row."""
    if not with_grad:
        with torch.no_grad():
            return _response_logp_sums(model, x, labels, with_grad=True)
    logits, _, _ = model(x)
    logits = logits[:, :-1].float()
    targets = labels[:, 1:].long()
    mask = targets != -1
    logp = F.log_softmax(logits, dim=-1).gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(dim=1)


@torch.no_grad()
def precompute_logps(
    model: Llama,
    tok: Tokenizer,
    pairs: list[dict],
    *,
    block_size: int = 512,
    batch_size: int = 32,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (chosen_logp_sum, rejected_logp_sum) arrays for pairs."""
    model.eval()
    c_out: list[float] = []
    r_out: list[float] = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        for key, bucket in (("chosen", c_out), ("rejected", r_out)):
            xs, ls = [], []
            for p in chunk:
                x, labels = pair_example(tok, p["question"], p[key], block_size)
                xs.append(x)
                ls.append(labels)
            x = torch.tensor(np.stack(xs), device=device)
            labels = torch.tensor(np.stack(ls), device=device)
            sums = _response_logp_sums(model, x, labels, with_grad=False)
            bucket.extend(sums.float().cpu().tolist())
    return np.asarray(c_out, dtype=np.float32), np.asarray(r_out, dtype=np.float32)


def _length_checks(ret: dict, baseline: dict | None) -> dict:
    out: dict = {}
    if baseline and baseline.get("retention", {}).get("checklist_mean_tokens"):
        base_c = float(baseline["retention"]["checklist_mean_tokens"])
        base_h = float(baseline["retention"]["heldout16_mean_tokens"])
        out["checklist_length_ratio"] = ret["checklist_mean_tokens"] / base_c
        out["heldout16_length_ratio"] = ret["heldout16_mean_tokens"] / base_h
        out["length_guard_met"] = (
            out["checklist_length_ratio"] <= 1.10 and out["heldout16_length_ratio"] <= 1.10
        )
    return out


def _evaluate_dpo(
    model: Llama,
    tok: Tokenizer,
    pairs: list[dict],
    ref_w: np.ndarray,
    ref_l: np.ndarray,
    *,
    block_size: int,
    batch_size: int,
    device: torch.device,
    beta: float,
) -> dict:
    model.eval()
    w_lp, l_lp = precompute_logps(
        model, tok, pairs, block_size=block_size, batch_size=batch_size, device=device
    )
    families = [p["family"] for p in pairs]
    implicit = pref_metrics(w_lp - ref_w, l_lp - ref_l, families)
    raw = pref_metrics(w_lp, l_lp, families)
    return {
        "implicit_accuracy": implicit["accuracy"],
        "implicit_margin": float(np.mean((w_lp - ref_w) - (l_lp - ref_l))),
        "implicit_families": implicit["families"],
        "policy_likelihood_accuracy": raw["accuracy"],
        "policy_likelihood_margin": float(np.mean(w_lp - l_lp)),
        "policy_families": raw["families"],
        "pairs": len(pairs),
        "beta": beta,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/dpo-d26m-pref.yaml")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--baseline-json", default=None)
    ap.add_argument(
        "--dev-baseline-json", default="runs/2026-12-25-recipeB-baselines/dev_baseline.json"
    )
    ap.add_argument(
        "--dev-only",
        action="store_true",
        help="Recipe B tuning mode: train on train, report dev target + SFT dev loss only",
    )
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args(argv)

    config_path = Path(args.config)
    cfg, dcfg = load_phase_config(config_path, "dpo")
    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tok = Tokenizer.load(data_dir / "tok2048.model")
    tok_sha = sha256_file(data_dir / "tok2048.model")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    train_file = Path(dcfg["train_file"])
    dev_file = Path(dcfg["dev_file"])
    heldout_file = Path(dcfg["heldout_file"])
    parts = [("train", train_file), ("dev", dev_file)]
    if not args.dev_only:
        parts.append(("heldout", heldout_file))
    for part, f in parts:
        if not f.exists():
            raise SystemExit(f"{f} missing: run scripts/build_pref_data.py")
        info = _manifest_entry(manifest, "pref", part, f)
        if info is None or sha256_file(f) != info["sha256"]:
            raise SystemExit(f"{f}: missing/incorrect manifest pref record")
    train_pairs = load_pairs(train_file)
    dev_pairs = load_pairs(dev_file)
    heldout_pairs = [] if args.dev_only else load_pairs(heldout_file)
    beta = float(dcfg.get("beta", 0.1))
    dev_batch = int(dcfg.get("eval_batch_size", 64))
    anchor_weight = float(dcfg.get("anchor_weight", 0.0) or 0.0)
    anchor_batch = int(dcfg.get("anchor_batch", 8))
    anchor_seed = int(dcfg.get("anchor_seed", cfg.train.seed))
    dev_sft_path = Path("data/processed/sft_dev_100k.jsonl")
    if not dev_sft_path.exists():
        raise SystemExit(f"{dev_sft_path} missing")
    dev_sft_info = validate_sft_file(manifest, "dev", dev_sft_path)
    if sha256_file(dev_sft_path) != dev_sft_info["sha256"]:
        raise SystemExit(f"{dev_sft_path}: sha256 differs from manifest")
    dev_sft_pairs = load_pairs(dev_sft_path)
    anchor_path = None
    anchor_sha = None
    if anchor_weight > 0.0:
        anchor_path = Path(dcfg["anchor_file"])
        if not anchor_path.exists():
            raise SystemExit(f"{anchor_path} missing")
        ainfo = validate_sft_file(manifest, "train", anchor_path)
        anchor_sha = sha256_file(anchor_path)
        if anchor_sha != ainfo["sha256"]:
            raise SystemExit(f"{anchor_path}: sha256 differs from manifest")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"SDPA_BACKEND {configure_device_fallbacks(device)}", flush=True)
    seed_everything(cfg.train.seed)
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    init_path = args.init_from or dcfg.get("init_from")
    ref_path = dcfg.get("ref_from") or init_path
    if not init_path:
        raise SystemExit("dpo.init_from required")
    init_sha = sha256_file(init_path)
    ref_sha = sha256_file(ref_path)

    policy = Llama(cfg).to(device)
    ckpt = load_checkpoint(init_path, map_location="cpu")
    init_from_checkpoint(policy, ckpt, expected_tokenizer_sha256=tok_sha)
    print(f"INIT_FROM {init_path} step=0 (policy); ref {ref_path}", flush=True)
    ref = Llama(cfg).to(device)
    ckpt_ref = load_checkpoint(ref_path, map_location="cpu")
    init_from_checkpoint(ref, ckpt_ref, expected_tokenizer_sha256=tok_sha)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    print("precomputing reference log-probs ...", flush=True)
    t_ref = time.perf_counter()
    ref_train_w, ref_train_l = precompute_logps(
        ref, tok, train_pairs, block_size=cfg.train.block_size, batch_size=32, device=device
    )
    ref_dev_w, ref_dev_l = precompute_logps(
        ref, tok, dev_pairs, block_size=cfg.train.block_size, batch_size=dev_batch, device=device
    )
    ref_held_w = ref_held_l = None
    if not args.dev_only:
        ref_held_w, ref_held_l = precompute_logps(
            ref,
            tok,
            heldout_pairs,
            block_size=cfg.train.block_size,
            batch_size=dev_batch,
            device=device,
        )
    ref_wall = time.perf_counter() - t_ref
    print(f"reference log-probs done in {ref_wall:.1f}s", flush=True)

    baseline_json = None
    if args.baseline_json:
        bpath = Path(args.baseline_json)
        if bpath.exists():
            baseline_json = json.loads(bpath.read_text(encoding="utf-8"))
    dev_baseline = None
    dev_baseline_path = Path(args.dev_baseline_json)
    if dev_baseline_path.exists():
        dev_baseline = load_dev_baseline(dev_baseline_path)
    elif args.dev_only:
        raise SystemExit(f"{dev_baseline_path} missing: run scripts/diagnose_phase3.py first")
    anchor = None
    if anchor_weight > 0.0:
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

    optimizer = build_optimizer(policy, cfg)
    total_steps = int(args.max_steps or cfg.train.iters)
    epochs = int(dcfg.get("epochs", 1))
    batches = [
        idx
        for _, _, idx in epoch_batches(
            len(train_pairs), cfg.train.batch_size, epochs, cfg.train.seed
        )
    ]
    if total_steps > len(batches):
        raise SystemExit(f"steps {total_steps} > batches {len(batches)}")
    dtype, use_scaler = autocast_policy(device)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    policy.train()
    log_path = out_dir / "log.jsonl"
    log_f = open(log_path, "a", encoding="utf-8")
    losses: list[float] = []
    t_start = time.perf_counter()
    eval_interval = max(1, int(cfg.train.eval_interval))
    last_dev = None
    for step in range(total_steps):
        idx = np.asarray(batches[step], dtype=np.int64)
        xs_w, ls_w, xs_l, ls_l = [], [], [], []
        for i in idx:
            p = train_pairs[int(i)]
            x, labels = pair_example(tok, p["question"], p["chosen"], cfg.train.block_size)
            xs_w.append(x)
            ls_w.append(labels)
            x, labels = pair_example(tok, p["question"], p["rejected"], cfg.train.block_size)
            xs_l.append(x)
            ls_l.append(labels)
        x = torch.tensor(np.stack(xs_w + xs_l), device=device)
        labels = torch.tensor(np.stack(ls_w + ls_l), device=device)
        lr = lr_at(step, cfg.train.lr, cfg.train.warmup_iters, total_steps, cfg.train.min_lr_ratio)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        ctx = (
            torch.autocast(device.type, dtype=dtype)
            if dtype is not None
            else contextlib.nullcontext()
        )
        with ctx:
            sums = _response_logp_sums(policy, x, labels)
        ns = len(idx)
        lp_w, lp_l = sums[:ns].float(), sums[ns:].float()
        logits = beta * (
            (lp_w - torch.tensor(ref_train_w[idx], device=device))
            - (lp_l - torch.tensor(ref_train_l[idx], device=device))
        )
        loss = -F.logsigmoid(logits).mean()
        dpo_loss_val = float(loss.detach())
        anchor_loss_val = None
        if anchor is not None:
            ax, al = anchor.next_batch(device)
            with ctx:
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
        lv = float(loss.detach())
        if not math.isfinite(lv):
            raise FloatingPointError(f"non-finite DPO loss at step {step}")
        losses.append(lv)
        with torch.no_grad():
            wins = float((logits.detach() > 0).float().mean())
        row = {
            "step": step,
            "lr": lr,
            "loss": lv,
            "dpo_loss": dpo_loss_val,
            "anchor_loss": anchor_loss_val,
            "anchor_weight": anchor_weight,
            "grad_norm": grad_norm,
            "batch_implicit_accuracy": wins,
            "implicit_margin": float(logits.detach().mean()),
        }
        if (step + 1) % eval_interval == 0 or step == total_steps - 1:
            last_dev = _evaluate_dpo(
                policy,
                tok,
                dev_pairs,
                ref_dev_w,
                ref_dev_l,
                block_size=cfg.train.block_size,
                batch_size=dev_batch,
                device=device,
                beta=beta,
            )
            row["dev_implicit_accuracy"] = last_dev["implicit_accuracy"]
            print(
                f"STEP {step} loss {lv:.4f} dev_implicit_acc {last_dev['implicit_accuracy']:.4f}",
                flush=True,
            )
        if step == 0 or (step + 1) % max(1, cfg.train.log_interval) == 0 or step == total_steps - 1:
            row["elapsed_s"] = max(time.perf_counter() - t_start, 1e-9)
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
    log_f.close()
    train_wall = time.perf_counter() - t_start

    dev_sft = evaluate_pairs(
        policy,
        tok,
        dev_sft_pairs,
        block_size=cfg.train.block_size,
        batch_size=dev_batch,
        device=device,
    )
    d_s2 = float(dev_baseline["s2_dev_sft_pair_loss"]) if dev_baseline else None
    dev_ratio = (dev_sft["loss"] / d_s2) if d_s2 else None
    if args.dev_only:
        dev_target = _evaluate_dpo(
            policy,
            tok,
            dev_pairs,
            ref_dev_w,
            ref_dev_l,
            block_size=cfg.train.block_size,
            batch_size=dev_batch,
            device=device,
            beta=beta,
        )
        eligible_target = dev_target["implicit_accuracy"] >= 0.65
        eligible_ret = dev_ratio is not None and dev_ratio <= 1.05
        eligible = bool(eligible_target and eligible_ret)
        result = {
            "mode": "dev-only",
            "steps": total_steps,
            "first_loss": losses[0],
            "final_loss": losses[-1],
            "loss_mean": float(np.mean(losses)),
            "train_wall_s": train_wall,
            "ref_precompute_wall_s": ref_wall,
            "anchor_weight": anchor_weight,
            "anchor_file": str(anchor_path) if anchor_path else None,
            "anchor_file_sha256": anchor_sha,
            "anchor_batch": anchor_batch,
            "dev": dev_target,
            "dev_sft_loss": dev_sft["loss"],
            "dev_baseline_s2_loss": d_s2,
            "dev_sft_loss_ratio": dev_ratio,
            "eligible_target": eligible_target,
            "eligible_retention": eligible_ret,
            "eligible": eligible,
        }
        (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(
            "RECIPE_B_DPO_DEV "
            + json.dumps(
                {
                    "dev_implicit_acc": dev_target["implicit_accuracy"],
                    "dev_sft_loss": dev_sft["loss"],
                    "dev_sft_loss_ratio": dev_ratio,
                    "eligible": eligible,
                    "train_wall_s": train_wall,
                }
            ),
            flush=True,
        )
        return 0

    ckpt_path = out_dir / "ckpt.pt"
    save_checkpoint(
        ckpt_path,
        policy,
        optimizer,
        step=total_steps,
        cfg=cfg,
        manifest_sha256=manifest_sha,
        tokenizer_sha256=tok_sha,
    )
    (out_dir / "config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")

    held = _evaluate_dpo(
        policy,
        tok,
        heldout_pairs,
        ref_held_w,
        ref_held_l,
        block_size=cfg.train.block_size,
        batch_size=dev_batch,
        device=device,
        beta=beta,
    )
    print("held-out DPO done; running retention ...", flush=True)
    ret = sft_retention(
        policy,
        tok,
        cfg,
        data_dir,
        manifest_path,
        device=device,
        eval_batch_size=dev_batch,
    )
    ret_public = {k: v for k, v in ret.items() if k != "checklist_rows"}
    len_checks = _length_checks(ret, baseline_json)
    retention_ok = {
        "sft_heldout_loss_le_0.994615": ret["sft_heldout_loss"] <= SFT_HELDOUT_LIMIT,
        "val_bpb_le_0.405990": ret["val_bpb"] <= 0.405990,
        "checklist_12_of_12": ret["checklist_passed"] == ret["checklist_total"] == 12,
    }
    if len_checks:
        retention_ok["length_guard_le_1.10x"] = bool(len_checks["length_guard_met"])
    retention_ok["retention_met"] = all(retention_ok.values())
    bar = {
        "heldout_accuracy_ge_0.65": held["implicit_accuracy"] >= 0.65,
        "retention": retention_ok,
        "met": bool(held["implicit_accuracy"] >= 0.65 and retention_ok["retention_met"]),
    }
    result = {
        "steps": total_steps,
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "loss_mean": float(np.mean(losses)),
        "train_wall_s": train_wall,
        "ref_precompute_wall_s": ref_wall,
        "dev": last_dev,
        "heldout": held,
        "retention": ret_public,
        "length_checks": len_checks,
        "bar": bar,
        "anchor_weight": anchor_weight,
        "anchor_file": str(anchor_path) if anchor_path else None,
        "anchor_file_sha256": anchor_sha,
        "anchor_batch": anchor_batch,
        "dev_sft_loss": dev_sft["loss"],
        "dev_baseline_s2_loss": d_s2,
        "dev_sft_loss_ratio": dev_ratio,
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
            "train_file": str(train_file),
            "train_file_sha256": sha256_file(train_file),
            "pairs": len(train_pairs),
            "dev_file": str(dev_file),
            "heldout_file": str(heldout_file),
            "heldout_file_sha256": sha256_file(heldout_file),
            "epochs": epochs,
            "lr": cfg.train.lr,
            "warmup_iters": cfg.train.warmup_iters,
            "beta": beta,
            "anchor_weight": anchor_weight,
            "anchor_file": str(anchor_path) if anchor_path else None,
            "anchor_file_sha256": anchor_sha,
            "anchor_batch": anchor_batch,
            "dev_sft_loss": round(dev_sft["loss"], 6),
            "dev_sft_loss_ratio": round(dev_ratio, 6) if dev_ratio else None,
            "reference_logp_precompute": "yes (frozen reference, response-token sums, incl. EOS)",
            "ref_precompute_wall_s": round(ref_wall, 1),
            "train_wall_s": round(train_wall, 1),
        },
    )
    fam_rows = []
    for fam, m in held["implicit_families"].items():
        raw = held["policy_families"][fam]
        fam_rows.append(
            {
                "family": fam,
                "pairs": m["pairs"],
                "implicit_accuracy": f"{m['accuracy']:.4f}",
                "implicit_margin": f"{m['margin_mean']:+.4f}",
                "policy_acc": f"{raw['accuracy']:.4f}",
            }
        )
    sections = [
        (
            "Training",
            _md_table(
                [
                    {
                        "steps": total_steps,
                        "first_loss": f"{losses[0]:.4f}",
                        "final_loss": f"{losses[-1]:.4f}",
                        "mean_loss": f"{np.mean(losses):.4f}",
                        "wall_s": f"{train_wall:.1f}",
                    }
                ],
                ["steps", "first_loss", "final_loss", "mean_loss", "wall_s"],
            ),
        ),
        (
            "Held-out preference (reserved rows 5,000–9,999)",
            _md_table(
                [
                    {
                        "metric": "implicit reward accuracy",
                        "value": f"{held['implicit_accuracy']:.4f}",
                    },
                    {
                        "metric": "implicit reward margin",
                        "value": f"{held['implicit_margin']:+.4f}",
                    },
                    {
                        "metric": "policy likelihood accuracy",
                        "value": f"{held['policy_likelihood_accuracy']:.4f}",
                    },
                    {
                        "metric": "policy likelihood margin",
                        "value": f"{held['policy_likelihood_margin']:+.4f}",
                    },
                    {"metric": "pairs", "value": held["pairs"]},
                ],
                ["metric", "value"],
            ),
        ),
        (
            "Held-out per corruption family",
            _md_table(
                fam_rows,
                [
                    "family",
                    "pairs",
                    "implicit_accuracy",
                    "implicit_margin",
                    "policy_acc",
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
                        "value": f"{ret['checklist_mean_tokens']:.2f}"
                        + (
                            f" ({len_checks['checklist_length_ratio']:.3f}x S2)"
                            if len_checks
                            else ""
                        ),
                    },
                    {
                        "metric": "mean output tokens (16 held-out prompts)",
                        "value": f"{ret['heldout16_mean_tokens']:.2f}"
                        + (
                            f" ({len_checks['heldout16_length_ratio']:.3f}x S2)"
                            if len_checks
                            else ""
                        ),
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
                        "check": "held-out implicit accuracy >= 0.65",
                        "value": bar["heldout_accuracy_ge_0.65"],
                    },
                    *[{"check": k, "value": v} for k, v in retention_ok.items()],
                    {"check": "BAR MET", "value": bar["met"]},
                ],
                ["check", "value"],
            ),
        ),
    ]
    report_path = Path(args.report) if args.report else out_dir / "report.md"
    write_md_report(report_path, "DPO report", header, sections)
    print(f"DPO_HELDOUT_ACC {held['implicit_accuracy']:.6f}")
    print(f"DPO_RETENTION_OK {retention_ok['retention_met']}")
    print(f"DPO_BAR {'met' if bar['met'] else 'not_met'}")
    print(f"REPORT {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
