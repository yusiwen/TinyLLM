"""Training: optimizer, autocast policy, synthetic/real batches, CLI entry."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from tinyllm.config import Config, load_config
from tinyllm.data import PAD_TOKEN_ID, DocumentSampler, TokenizedSplit
from tinyllm.lr import lr_at
from tinyllm.model import Llama

# --------------------------------------------------------------------------- precision


def autocast_for_capability(major: int, minor: int) -> tuple[str | None, bool]:
    """Autocast dtype name and GradScaler flag for a CUDA compute capability.

    sm_80+ (Ampere, Hopper, Blackwell / GB10) -> bf16, no scaler;
    sm_75 and older (Turing 2080 Ti) -> fp16 + GradScaler (no bf16 support).
    """
    if major >= 8:
        return "bfloat16", False
    return "float16", True


def autocast_policy(device: torch.device) -> tuple[torch.dtype | None, bool]:
    if device.type != "cuda":
        return None, False
    name, use_scaler = autocast_for_capability(*torch.cuda.get_device_capability(device))
    return getattr(torch, name), use_scaler


def configure_device_fallbacks(device: torch.device) -> str:
    """sm_121 (GB10) fallbacks: force the mem-efficient SDPA kernel; torch.compile stays off.

    On GB10 the flash/cudnn SDPA kernels are not usable, so we pin SDPA to mem_efficient and keep
    deterministic eager execution. On other devices the defaults are left untouched.
    """
    if device.type == "cuda" and torch.cuda.is_available():
        if torch.cuda.get_device_capability(device) == (12, 1):
            torch.backends.cuda.enable_flash_sdp(False)
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(False)
            torch.backends.cuda.enable_math_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            return "mem_efficient"
    return "default"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- optimizer


def build_optimizer(model: torch.nn.Module, cfg: Config) -> torch.optim.AdamW:
    t = cfg.train
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": t.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=t.lr, betas=(t.beta1, t.beta2))


# --------------------------------------------------------------------------- checkpoints


def save_checkpoint(
    path: str | Path,
    model: Llama,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    cfg: Config,
    manifest_sha256: str | None = None,
    tokenizer_sha256: str | None = None,
) -> None:
    """Self-describing checkpoint: config + hashes + rng + weights (+ optimizer for resume)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": 1,
        "config": cfg.to_dict(),
        "config_hash": cfg.config_hash,
        "step": step,
        "seed": cfg.train.seed,
        "manifest_sha256": manifest_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "rng_state": torch.get_rng_state(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict:
    return torch.load(path, map_location=map_location)


_ARCH_KEYS = (
    "d_model", "n_layer", "n_head", "n_kv_heads", "vocab_size", "multiple_of", "tie_embedding",
)


def init_from_checkpoint(
    model: Llama,
    ckpt: dict,
    expected_tokenizer_sha256: str | None = None,
) -> Llama:
    """Weights-only initialisation for a new training run (fresh optimizer, step 0)."""
    saved = ckpt.get("config", {}).get("model", {})
    current = model.cfg.__dict__
    for key in _ARCH_KEYS:
        if key in saved and saved[key] != current[key]:
            raise ValueError(f"init_from mismatch on {key}: {saved[key]} != {current[key]}")
    saved_tok = ckpt.get("tokenizer_sha256")
    if expected_tokenizer_sha256 and saved_tok and saved_tok != expected_tokenizer_sha256:
        raise ValueError("init_from checkpoint tokenizer_sha256 mismatch")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model


# --------------------------------------------------------------------------- compile


def wrap_model_for_compile(model: torch.nn.Module, enabled: bool) -> torch.nn.Module:
    """Optionally wrap the model with torch.compile; eager execution stays the default."""
    if not enabled:
        return model
    return torch.compile(model)


# --------------------------------------------------------------------------- training


def synthetic_batch(
    batch_size: int,
    block_size: int,
    vocab_size: int,
    seed: int,
    step: int,
    device: torch.device,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed * 100_003 + step * 7 + 1)
    idx = torch.randint(0, vocab_size, (batch_size, block_size), generator=gen)
    return idx.to(device)


def train_steps(
    model: Llama,
    optimizer: torch.optim.Optimizer,
    cfg: Config,
    steps: int,
    device: torch.device,
    *,
    synthetic: bool = True,
    sampler: DocumentSampler | None = None,
    eval_fn=None,
    log_path: str | Path | None = None,
) -> dict:
    """Run `steps` optimizer steps on synthetic tokens or a DocumentSampler.

    Each optimizer step consumes `train.grad_accum` micro-batches and scales each micro loss by
    1 / grad_accum before backward. `tokens` counts every micro-batch token. eval_fn(step) ->
    metrics dict is called at `train.eval_interval` and at the final step. Logs one JSON line per
    log_interval (plus validation metrics when evaluated).
    """
    t = cfg.train
    dtype, use_scaler = autocast_policy(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None
    model.train()
    loss_val = float("nan")
    first_loss = None
    grad_norm = 0.0
    last_val: dict | None = None
    loss_all_sum = 0.0
    loss_post_sum = 0.0
    loss_post_n = 0
    steps_done = 0
    eval_every = max(1, t.eval_interval)
    tokens_per_step = t.batch_size * t.block_size * t.grad_accum
    log_f = open(log_path, "a", encoding="utf-8") if log_path else None
    t_start = time.perf_counter()
    n_params = sum(p.numel() for p in model.parameters())
    try:
        for step in range(steps):
            lr = lr_at(step, t.lr, t.warmup_iters, t.iters, t.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            micro_done = 0
            for micro in range(t.grad_accum):
                micro_step = step * t.grad_accum + micro
                if synthetic:
                    idx = synthetic_batch(
                        t.batch_size, t.block_size, cfg.model.vocab_size, t.seed, micro_step, device
                    )
                    labels = idx
                else:
                    if sampler is None:
                        raise ValueError("real-data training needs a DocumentSampler")
                    x_np, lab_np = sampler.next_batch()
                    idx = torch.from_numpy(x_np).to(device)
                    labels = torch.from_numpy(lab_np).to(device)
                with torch.autocast(
                    device_type=device.type, dtype=dtype, enabled=dtype is not None
                ):
                    _, loss, _ = model(idx, labels=labels)
                scaled = loss / t.grad_accum
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                loss_sum += float(loss.detach())
                micro_done += 1
            if scaler is not None and scaler.is_enabled():
                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip))
                scaler.step(optimizer)
                scaler.update()
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip))
                optimizer.step()
            loss_val = loss_sum / micro_done
            if first_loss is None:
                first_loss = loss_val
            loss_all_sum += loss_val
            steps_done += 1
            if step >= t.warmup_iters:
                loss_post_sum += loss_val
                loss_post_n += 1
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"non-finite loss at step {step}: {loss_val}")
            row = {
                "step": step,
                "tokens": (step + 1) * tokens_per_step,
                "lr": lr,
                "loss": loss_val,
                "grad_norm": grad_norm,
            }
            if eval_fn is not None and (
                (step + 1) % eval_every == 0 or step == steps - 1
            ):
                last_val = eval_fn(step)
                if last_val:
                    row["val_loss"] = last_val.get("loss")
                    if "bpb" in last_val:
                        row["val_bpb"] = last_val["bpb"]
            if log_f is not None and (
                step == 0 or (step + 1) % t.log_interval == 0 or step == steps - 1
            ):
                elapsed = max(time.perf_counter() - t_start, 1e-9)
                tok_total = (step + 1) * tokens_per_step
                row["tok_per_s"] = tok_total / elapsed
                row["tflops"] = 6.0 * n_params * tok_total / elapsed / 1e12
                row["peak_mem_gb"] = (
                    torch.cuda.max_memory_allocated(device) / 1e9
                    if device.type == "cuda"
                    else 0.0
                )
                row["elapsed_s"] = elapsed
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
    finally:
        if log_f is not None:
            log_f.close()
    return {
        "first_loss": first_loss,
        "final_loss": loss_val,
        "grad_norm": grad_norm,
        "tokens": steps * tokens_per_step,
        "last_val": last_val,
        "loss_mean": loss_all_sum / steps_done if steps_done else float("nan"),
        "loss_excl_warmup": (loss_post_sum / loss_post_n) if loss_post_n else None,
        "warmup_steps_excluded": min(steps, t.warmup_iters),
    }

# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train TinyLLM.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--synthetic", action="store_true", help="use random tokens (no data needed)")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--steps", type=int, default=None, help="override train.iters")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument(
        "--init-from", default=None, help="initialise weights from a checkpoint (step 0)"
    )
    ap.add_argument("--manifest-sha", default=None)
    ap.add_argument("--tokenizer-sha", default=None)
    ap.add_argument(
        "--compile", action="store_true", help="wrap the model with torch.compile (default: eager)"
    )
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.steps is not None or args.seed is not None:
        train = dict(cfg.train.__dict__)
        if args.steps is not None:
            train["iters"] = args.steps
        if args.seed is not None:
            train["seed"] = args.seed
        cfg = Config(name=cfg.name, model=cfg.model, train=type(cfg.train)(**train))
    cfg.validate()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    backend = configure_device_fallbacks(device)
    print(f"SDPA_BACKEND {backend}")
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(cfg.train.seed)
    base_model = Llama(cfg).to(device)
    if args.init_from:
        ckpt = load_checkpoint(args.init_from, map_location="cpu")
        init_from_checkpoint(base_model, ckpt, expected_tokenizer_sha256=args.tokenizer_sha)
        print(f"INIT_FROM {args.init_from} step=0 (weights only)")
    optimizer = build_optimizer(base_model, cfg)
    model = wrap_model_for_compile(base_model, args.compile)
    if args.compile:
        print("COMPILE on")

    sampler = None
    eval_fn = None
    manifest_sha = args.manifest_sha
    tok_sha = args.tokenizer_sha
    data_dir = Path(args.data_dir)
    if not args.synthetic:
        man_path = data_dir / "manifest.json"
        if not man_path.exists():
            raise FileNotFoundError(f"{man_path} missing: run scripts/prep_corpus.py first")
        manifest_sha = manifest_sha or hashlib.sha256(man_path.read_bytes()).hexdigest()
        tok_name = "tok512" if cfg.model.vocab_size == 512 else "tok2048"
        tok_path = data_dir / f"{tok_name}.model"
        if tok_path.exists():
            from tinyllm.tokenizer import sha256_file

            tok_sha = tok_sha or sha256_file(tok_path)
        train_split = TokenizedSplit(
            data_dir / "tokenized" / tok_name / "train.bin",
            data_dir / "tokenized" / tok_name / "train.offsets.npy",
        )
        val_split = TokenizedSplit(
            data_dir / "tokenized" / tok_name / "val.bin",
            data_dir / "tokenized" / tok_name / "val.offsets.npy",
        )
        sampler = DocumentSampler(
            train_split,
            cfg.train.batch_size,
            cfg.train.block_size,
            base_seed=cfg.train.seed,
            pad_id=PAD_TOKEN_ID,
        )

        from tinyllm.evaluate import (
            add_bpb,
            evaluate_tokens,
            split_meta_from_manifest,
        )

        val_meta = split_meta_from_manifest(man_path, cfg.model.vocab_size, "val")

        def do_eval(step: int) -> dict:
            res = evaluate_tokens(
                base_model,
                val_split,
                block_size=cfg.train.block_size,
                batch_size=64,
                device=device,
            )
            res = add_bpb(res, val_meta["tokens"], val_meta["bytes"])
            res["step"] = step
            return res

        eval_fn = do_eval

    stats = train_steps(
        model,
        optimizer,
        cfg,
        cfg.train.iters,
        device,
        synthetic=args.synthetic,
        sampler=sampler,
        eval_fn=eval_fn,
        log_path=out_dir / "log.jsonl",
    )
    ckpt_path = out_dir / "ckpt.pt"
    save_checkpoint(
        ckpt_path,
        base_model,
        optimizer,
        step=cfg.train.iters,
        cfg=cfg,
        manifest_sha256=manifest_sha,
        tokenizer_sha256=tok_sha,
    )
    (out_dir / "config.yaml").write_text(Path(args.config).read_text())
    print(f"CONFIG_HASH {cfg.config_hash}")
    print(f"FINAL_LOSS {stats['final_loss']:.6f}")
    if stats.get("loss_excl_warmup") is not None:
        print(
            f"LOSS_EXCL_WARMUP {stats['loss_excl_warmup']:.6f} "
            f"(excluded {stats['warmup_steps_excluded']} warmup rows; "
            f"mean all {stats['loss_mean']:.6f})"
        )
    if stats.get("last_val"):
        print("VAL " + json.dumps(stats["last_val"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
