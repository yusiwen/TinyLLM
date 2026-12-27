"""Phase 2 SFT: template turn construction, masked objective, training loop, evaluation.

PLAN (TinyLLM-plan) section 13. This module is additive: it reuses `cross_entropy` with
arbitrary labels, `init_from_checkpoint`, `build_optimizer`, `lr_at`, `DocumentSampler`
and `evaluate_tokens` from Phase 1 and never edits them.

Template (one turn, chapter-26 E5 construction; BOS/EOS are token ids, not text):

    [BOS] User: {question} [EOS] [BOS] Assistant: {story} [EOS]

`tokenize_turn` splits the rendered turn after the `Assistant:` role pieces: everything
before is prompt (labels -1), the story tokens plus the closing EOS are scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from tinyllm.config import Config
from tinyllm.data import PAD_TOKEN_ID, DocumentSampler, TokenizedSplit
from tinyllm.lr import lr_at
from tinyllm.model import Llama
from tinyllm.tokenizer import BOS_ID, EOS_ID, Tokenizer

TEMPLATE_VERSION = 1
TEMPLATE = "<s> User: {question} </s> <s> Assistant: {story} </s>"
DEFAULT_BLOCK_SIZE = 512


# --------------------------------------------------------------------------- template


def template_sha256() -> str:
    return hashlib.sha256(TEMPLATE.encode("utf-8")).hexdigest()


def prompt_ids(tok: Tokenizer, question: str) -> list[int]:
    """Token ids through the `Assistant:` role pieces (the role word is prompt, not scored)."""
    return [BOS_ID, *tok.encode(f"User: {question}"), EOS_ID, BOS_ID, *tok.encode("Assistant:")]


def turn_ids(tok: Tokenizer, question: str, story: str) -> tuple[list[int], list[int]]:
    """(prompt_ids, response_ids) of one rendered turn.

    `encode("Assistant:")` is a prefix of `encode("Assistant: {story}")`; the response is
    the remainder of the turn — the story tokens plus the closing EOS.
    """
    p = prompt_ids(tok, question)
    full = [
        BOS_ID, *tok.encode(f"User: {question}"), EOS_ID,
        BOS_ID, *tok.encode(f"Assistant: {story}"), EOS_ID,
    ]
    if full[: len(p)] != p:
        raise AssertionError("Assistant: role pieces are not a prefix of the rendered turn")
    return p, full[len(p):]


def make_example(
    tok: Tokenizer, question: str, story: str, block_size: int = DEFAULT_BLOCK_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """One pair as fixed-width (x, labels) arrays; label -1 = not scored.

    Mask rule (PLAN 13.3): every prompt token, including the role pieces, carries -1,
    and the label at the last prompt position is -1 as well (its shifted target would be
    a prompt token); response tokens and the closing EOS are scored; padding is -1.
    """
    p_ids, r_ids = turn_ids(tok, question, story)
    n_prompt = len(p_ids)
    seq = p_ids + r_ids
    if len(seq) > block_size:
        raise ValueError(f"pair is {len(seq)} tokens > block_size {block_size}")
    x = np.full(block_size, PAD_TOKEN_ID, dtype=np.int64)
    labels = np.full(block_size, -1, dtype=np.int64)
    x[: len(seq)] = seq
    labels[: len(seq)] = seq
    labels[:n_prompt] = -1
    return x, labels


# --------------------------------------------------------------------------- dataset


class SFTDataset:
    """Pairs from data/processed/sft_*.jsonl; one pair = one fixed-width example (PLAN 13.2)."""

    def __init__(self, path: str | Path, tok: Tokenizer, block_size: int = DEFAULT_BLOCK_SIZE):
        self.path = Path(path)
        self.tok = tok
        self.block_size = block_size
        self.pairs = [
            json.loads(line) for line in open(path, encoding="utf-8") if line.strip()
        ]
        if not self.pairs:
            raise ValueError(f"{path}: no pairs")

    def __len__(self) -> int:
        return len(self.pairs)

    def example(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        pair = self.pairs[index]
        return make_example(self.tok, pair["question"], pair["story"], self.block_size)

    def batch(self, indices) -> tuple[np.ndarray, np.ndarray]:
        xs, ls = [], []
        for i in indices:
            x, labels = self.example(int(i))
            xs.append(x)
            ls.append(labels)
        return np.stack(xs), np.stack(ls)


def epoch_batches(n: int, batch_size: int, epochs: int, seed: int):
    """Yield (epoch, step_in_epoch, indices) with one seeded shuffle per epoch."""
    for epoch in range(epochs):
        order = np.random.default_rng(seed + epoch).permutation(n)
        for start in range(0, n - batch_size + 1, batch_size):
            yield epoch, start // batch_size, order[start : start + batch_size]


# --------------------------------------------------------------------------- training


def sft_loss(
    model: Llama,
    x: torch.Tensor,
    labels: torch.Tensor,
    *,
    pre_x: torch.Tensor | None = None,
    pre_labels: torch.Tensor | None = None,
    lambda_mix: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Masked CE on one SFT batch, optionally mixed with a pretraining batch (PLAN 13.4)."""
    _, loss_sft, _ = model(x, labels=labels)
    stats = {"loss_sft": float(loss_sft.detach())}
    if pre_x is None or lambda_mix <= 0.0:
        return loss_sft, stats
    _, loss_pre, _ = model(pre_x, labels=pre_labels)
    total = (1.0 - lambda_mix) * loss_sft + lambda_mix * loss_pre
    stats["loss_pre"] = float(loss_pre.detach())
    stats["loss"] = float(total.detach())
    return total, stats


def train_sft(
    model: Llama,
    optimizer: torch.optim.Optimizer,
    cfg: Config,
    sft_cfg: dict,
    dataset: SFTDataset,
    device: torch.device,
    *,
    pretrain_sampler: DocumentSampler | None = None,
    eval_fn=None,
    log_path: str | Path | None = None,
    steps: int | None = None,
) -> dict:
    """Run `cfg.train.iters` SFT steps (PLAN 13.4).

    With `sft.lambda_mix > 0`, every tenth step also sees a Phase-1 pretraining batch from
    `pretrain_sampler` and optimises `(1 - lambda) * L_sft + lambda * L_pre`.
    """
    t = cfg.train
    total_steps = int(steps if steps is not None else t.iters)
    lam = float(sft_cfg.get("lambda_mix", 0.0))
    epochs = int(sft_cfg.get("epochs", 1))
    if lam > 0 and pretrain_sampler is None:
        raise ValueError("lambda_mix > 0 needs a pretraining sampler")
    batches = [idx for _, _, idx in epoch_batches(len(dataset), t.batch_size, epochs, t.seed)]
    if total_steps > len(batches):
        raise ValueError(
            f"steps {total_steps} > epochs*batches {len(batches)}: "
            "raise sft.epochs or lower train.iters"
        )
    model.train()
    log_f = open(log_path, "a", encoding="utf-8") if log_path else None
    losses: list[float] = []
    grad_norm = 0.0
    last_val: dict | None = None
    step = -1
    t_start = time.perf_counter()
    try:
        for step in range(total_steps):
            x_np, l_np = dataset.batch(batches[step])
            x = torch.from_numpy(x_np).to(device)
            labels = torch.from_numpy(l_np).to(device)
            lr = lr_at(step, t.lr, t.warmup_iters, total_steps, t.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            pre_x = pre_labels = None
            if lam > 0 and step % 10 == 9:
                px, pl = pretrain_sampler.next_batch()
                pre_x = torch.from_numpy(px).to(device)
                pre_labels = torch.from_numpy(pl).to(device)
            loss, stats = sft_loss(
                model, x, labels, pre_x=pre_x, pre_labels=pre_labels, lambda_mix=lam
            )
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip))
            optimizer.step()
            loss_val = float(loss.detach())
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"non-finite loss at step {step}: {loss_val}")
            losses.append(loss_val)
            row = {
                "step": step,
                "lr": lr,
                "loss": loss_val,
                "loss_sft": stats["loss_sft"],
                "grad_norm": grad_norm,
            }
            if "loss_pre" in stats:
                row["loss_pre"] = stats["loss_pre"]
            if eval_fn is not None and (
                (step + 1) % max(1, t.eval_interval) == 0 or step == total_steps - 1
            ):
                last_val = eval_fn(step)
                if last_val:
                    row["heldout_loss"] = last_val.get("loss")
            if log_f is not None and (
                step == 0 or (step + 1) % t.log_interval == 0 or step == t.iters - 1
            ):
                row["elapsed_s"] = max(time.perf_counter() - t_start, 1e-9)
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
    finally:
        if log_f is not None:
            log_f.close()
    steps_done = step + 1
    return {
        "steps": steps_done,
        "first_loss": losses[0] if losses else float("nan"),
        "final_loss": losses[-1] if losses else float("nan"),
        "loss_mean": float(np.mean(losses)) if losses else float("nan"),
        "grad_norm": grad_norm,
        "last_val": last_val,
    }


# --------------------------------------------------------------------------- evaluation


@torch.no_grad()
def evaluate_pairs(
    model: Llama,
    tok: Tokenizer,
    pairs: list[dict],
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
) -> dict:
    """Mean masked CE over the scored (response) tokens of a held-out pair list."""
    device = torch.device(device)
    was_training = model.training
    model.eval()
    total, n_targets = 0.0, 0
    xs, ls = [], []

    def flush() -> None:
        nonlocal total, n_targets
        if not xs:
            return
        x = torch.tensor(np.stack(xs), device=device)
        labels = torch.tensor(np.stack(ls), device=device)
        logits, _, _ = model(x)
        logits = logits[:, :-1].float()
        targets = labels[:, 1:].long()
        mask = targets != -1
        n = int(mask.sum())
        if n:
            ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                ignore_index=-1, reduction="sum",
            )
            total += float(ce)
            n_targets += n
        xs.clear()
        ls.clear()

    for pair in pairs:
        x, labels = make_example(tok, pair["question"], pair["story"], block_size)
        xs.append(x)
        ls.append(labels)
        if len(xs) >= batch_size:
            flush()
    flush()
    if was_training:
        model.train()
    loss = total / n_targets if n_targets else float("nan")
    return {
        "loss": loss,
        "ppl": math.exp(loss) if math.isfinite(loss) else float("nan"),
        "n_targets": n_targets,
        "n_pairs": len(pairs),
    }


def load_checklist(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return list(data["items"])


def run_checklist(
    model: Llama,
    tok: Tokenizer,
    items: list[dict],
    *,
    device: torch.device | str = "cpu",
    max_new_tokens: int = 512,
) -> list[dict]:
    """Greedy-decode each checklist prompt and apply the three-line rule (PLAN 13.5)."""
    device = torch.device(device)
    rows = []
    for item in items:
        prompt = prompt_ids(tok, item["prompt"])
        x = torch.tensor([prompt], dtype=torch.long, device=device)
        ids = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.0, eos_id=EOS_ID)
        new = ids[0, len(prompt):].tolist()
        eos_seen = EOS_ID in new
        text = tok.decode([i for i in new if i != EOS_ID]).strip()
        low = text.lower()
        expect = [w.lower() for w in item.get("expect_any", [])]
        kept = (not expect) or any(w in low for w in expect)
        rows.append(
            {
                "id": item["id"],
                "group": item["group"],
                "prompt": item["prompt"],
                "output": text,
                "eos": eos_seen,
                "expect_any": kept,
                "pass": bool(eos_seen and kept and len(text) > 0),
            }
        )
    return rows


def checklist_summary(rows: list[dict]) -> dict:
    groups: dict[str, dict] = {}
    for row in rows:
        g = groups.setdefault(row["group"], {"items": 0, "passed": 0})
        g["items"] += 1
        g["passed"] += int(row["pass"])
    return groups


def write_report(path: str | Path, header: dict, metrics: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# SFT report", ""]
    lines += [f"- {k}: {v}" for k, v in header.items()]
    lines += [
        "",
        "## Training",
        "",
        f"- steps: {metrics['steps']}",
        f"- first / final loss: {metrics['first_loss']:.4f} / {metrics['final_loss']:.4f}",
        f"- mean loss: {metrics['loss_mean']:.4f}",
    ]

    def pair_table(title: str, key: str, m: dict) -> None:
        lines.extend([
            "", f"## {title}", "", "| metric | value |", "|---|---|",
            f"| {key} loss (nats/token, response only) | {m['loss']:.4f} |",
            f"| {key} ppl | {m['ppl']:.2f} |",
            f"| scored targets / pairs | {m['n_targets']} / {m['n_pairs']} |",
        ])
        if "reduction_vs_base_pct" in m:
            lines.append(f"| reduction vs base | {m['reduction_vs_base_pct']:.1f}% |")

    if metrics.get("dev"):
        pair_table(metrics.get("dev_title", "Dev pairs (carved from train rows)"), "dev",
                   metrics["dev"])
    if metrics.get("heldout"):
        pair_table(
            metrics.get("heldout_title", "Held-out pairs (reserved rows 5,000–9,999)"),
            "held-out", metrics["heldout"],
        )
    if metrics.get("val"):
        val = metrics["val"]
        lines += [
            "", "## Forgetting (story val split)", "", "| metric | value |", "|---|---|",
            f"| val loss (nats/token) | {val['loss']:.4f} |",
            f"| val ppl | {val['ppl']:.2f} |",
            f"| val bpb | {val['bpb']:.6f} |",
            f"| Δ_forget (bpb) | {val['delta_bpb']:+.6f} |",
        ]
    if metrics.get("checklist"):
        lines += [
            "", "## Format checklist", "", "| id | group | pass | output |", "|---|---|---|---|",
        ]
        for row in metrics["checklist"]:
            out = row["output"].replace("|", "\\|")[:120]
            lines.append(
                f"| {row['id']} | {row['group']} | {'yes' if row['pass'] else 'no'} | {out} |"
            )
    path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- CLI


def load_sft_config(path: str | Path) -> tuple[Config, dict]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = Config.from_dict({"name": raw["name"], "model": raw["model"], "train": raw["train"]})
    sft_cfg = dict(raw.get("sft") or {})
    if raw.get("lora"):
        sft_cfg["lora"] = dict(raw["lora"])
    return cfg, sft_cfg


def _resolve_entry(manifest: dict, path: Path) -> dict | None:
    """Look up a recorded file entry (base `sft` block or one of its `variants`)."""
    sft = manifest.get("sft") or {}
    entries = []
    for part in ("train", "dev", "heldout"):
        if sft.get(part):
            entries.append(sft[part])
    for var in (sft.get("variants") or {}).values():
        for part in ("train", "dev", "heldout"):
            if var.get(part):
                entries.append(var[part])
    target = str(path)
    for entry in entries:
        if entry.get("file") == target:
            return entry
    return None


def _load_pairs(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main(argv: list[str] | None = None) -> int:
    from tinyllm.evaluate import add_bpb, evaluate_tokens, split_meta_from_manifest
    from tinyllm.tokenizer import sha256_file
    from tinyllm.train import (
        build_optimizer,
        configure_device_fallbacks,
        init_from_checkpoint,
        load_checkpoint,
        save_checkpoint,
        seed_everything,
        wrap_model_for_compile,
    )

    ap = argparse.ArgumentParser(description="Phase 2 SFT on C-11M (PLAN section 13).")
    ap.add_argument("--config", required=True, help="SFT config (configs/sft-c11m.yaml)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--init-from", default=None, help="override sft.init_from")
    ap.add_argument("--lambda", dest="lambda_mix", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None, help="override train.lr")
    ap.add_argument("--checklist", default=None, help="path to sft-checklist.yaml")
    ap.add_argument("--max-steps", type=int, default=None, help="debug: stop early")
    ap.add_argument("--compile", action="store_true", help="wrap the model with torch.compile")
    ap.add_argument(
        "--eval-only", action="store_true",
        help="evaluate --init-from on --eval-file (default: the held-out pairs) and exit",
    )
    ap.add_argument("--eval-file", default=None, help="pair file for --eval-only")
    ap.add_argument("--base-heldout-loss", type=float, default=None,
                    help="base model held-out pair loss (for the reduction line)")
    ap.add_argument("--no-heldout", action="store_true",
                    help="skip the final held-out evaluation (dev-only sweep runs)")
    ap.add_argument("--no-samples", action="store_true", help="skip samples.md")
    ap.add_argument("--no-val", action="store_true", help="skip the story-val re-check")
    ap.add_argument("--report", default=None, help="report path (default: OUT_DIR/report.md)")
    ap.add_argument("--adapter", default=None, help="load a saved LoRA adapter for --eval-only")
    args = ap.parse_args(argv)

    cfg, sft_cfg = load_sft_config(args.config)
    if args.lambda_mix is not None:
        sft_cfg["lambda_mix"] = args.lambda_mix
    if args.epochs is not None:
        sft_cfg["epochs"] = args.epochs
    if args.lr is not None:
        from dataclasses import replace

        cfg = replace(cfg, train=replace(cfg.train, lr=args.lr))
        cfg.validate()
    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sft_block = manifest.get("sft")
    if not sft_block:
        raise SystemExit("manifest has no sft block: run scripts/build_sft_data.py first")
    tok = Tokenizer.load(data_dir / "tok2048.model")

    train_file = Path(sft_cfg["train_file"])
    heldout_file = Path(sft_cfg["heldout_file"])
    dev_file = Path(sft_cfg["dev_file"]) if sft_cfg.get("dev_file") else None
    for f in (train_file, heldout_file, *([dev_file] if dev_file else [])):
        if not f.exists():
            raise SystemExit(f"{f} missing: run scripts/build_sft_data.py first")
    train_meta = _resolve_entry(manifest, train_file)
    if train_meta is None:
        raise SystemExit(f"{train_file} is not recorded in the manifest sft block/variants")
    for f, meta in ((train_file, train_meta),
                    (heldout_file, _resolve_entry(manifest, heldout_file))):
        if meta and sha256_file(f) != meta["sha256"]:
            raise SystemExit(f"{f}: sha256 differs from the manifest record")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"SDPA_BACKEND {configure_device_fallbacks(device)}")
    seed_everything(cfg.train.seed)
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_sha = sha256_file(data_dir / "tok2048.model")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    model = Llama(cfg).to(device)
    init_path = args.init_from or sft_cfg.get("init_from")
    init_sha = None
    if init_path:
        ckpt = load_checkpoint(init_path, map_location="cpu")
        init_from_checkpoint(model, ckpt, expected_tokenizer_sha256=tok_sha)
        init_sha = sha256_file(init_path)
        print(f"INIT_FROM {init_path} step=0 (weights only)")

    lora_cfg = sft_cfg.get("lora")
    lora_stats = None
    if lora_cfg:
        from tinyllm.lora import apply_lora, load_adapter

        lora_stats = apply_lora(
            model,
            rank=int(lora_cfg.get("rank", 8)),
            alpha=float(lora_cfg.get("alpha", 16.0)),
            dropout=float(lora_cfg.get("dropout", 0.0)),
            targets=tuple(lora_cfg.get("targets", ("wq", "wk", "wv", "wo"))),
        )
        print(
            "LORA_APPLIED "
            f"modules={lora_stats['modules']} trainable={lora_stats['trainable_params']} "
            f"total={lora_stats['total_params']} rank={lora_stats['rank']} "
            f"alpha={lora_stats['alpha']} targets={lora_stats['targets']}"
        )
        if args.adapter:
            meta = load_adapter(model, args.adapter)
            print(f"LORA_LOADED {args.adapter} step={meta.get('step')}")

    val_split = TokenizedSplit(
        data_dir / "tokenized" / "tok2048" / "val.bin",
        data_dir / "tokenized" / "tok2048" / "val.offsets.npy",
    )

    def _val_bpb() -> dict:
        vres = evaluate_tokens(
            model, val_split, block_size=cfg.train.block_size, batch_size=64, device=device
        )
        vmeta = split_meta_from_manifest(manifest_path, cfg.model.vocab_size, "val")
        vres = add_bpb(vres, vmeta["tokens"], vmeta["bytes"])
        baseline_bpb = float(sft_cfg.get("baseline_val_bpb", 0.436430))
        return {
            "loss": vres["loss"], "ppl": vres["ppl"], "bpb": vres["bpb"],
            "delta_bpb": vres["bpb"] - baseline_bpb,
        }

    if args.eval_only:
        ef = Path(args.eval_file) if args.eval_file else heldout_file
        res = evaluate_pairs(
            model, tok, _load_pairs(ef), block_size=cfg.train.block_size,
            batch_size=int(sft_cfg.get("eval_batch_size", 64)), device=device,
        )
        out = {"file": str(ef), "pairs": res}
        if not args.no_val:
            out["val"] = {k: _val_bpb()[k] for k in ("loss", "ppl", "bpb")}
        print(json.dumps(out))
        return 0

    base_model = model
    optimizer = build_optimizer(base_model, cfg)
    model = wrap_model_for_compile(base_model, args.compile)
    if args.compile:
        print("COMPILE on")
    dataset = SFTDataset(train_file, tok, cfg.train.block_size)
    lam = float(sft_cfg.get("lambda_mix", 0.0))
    pretrain_sampler = None
    if lam > 0:
        pretrain_sampler = DocumentSampler(
            TokenizedSplit(
                data_dir / "tokenized" / "tok2048" / "train.bin",
                data_dir / "tokenized" / "tok2048" / "train.offsets.npy",
            ),
            cfg.train.batch_size,
            cfg.train.block_size,
            base_seed=cfg.train.seed,
            pad_id=PAD_TOKEN_ID,
        )
    dev_pairs = _load_pairs(dev_file) if dev_file else None
    eval_pairs = dev_pairs if dev_pairs is not None else _load_pairs(heldout_file)

    def do_eval(step: int) -> dict:
        res = evaluate_pairs(
            model, tok, eval_pairs, block_size=cfg.train.block_size,
            batch_size=int(sft_cfg.get("eval_batch_size", 64)), device=device,
        )
        res["step"] = step
        return res

    t_train = time.perf_counter()
    stats = train_sft(
        model, optimizer, cfg, sft_cfg, dataset, device,
        pretrain_sampler=pretrain_sampler, eval_fn=do_eval, log_path=out_dir / "log.jsonl",
        steps=args.max_steps,
    )
    train_wall = time.perf_counter() - t_train
    adapter_meta = None
    if lora_stats is not None:
        from tinyllm.lora import save_adapter

        ckpt_path = out_dir / "adapter.pt"
        adapter_meta = save_adapter(
            ckpt_path,
            base_model,
            step=stats["steps"],
            lora=lora_stats,
            base_checkpoint=str(init_path),
            base_checkpoint_sha256=init_sha or "",
            tokenizer_sha256=tok_sha,
            manifest_sha256=manifest_sha,
            config=cfg.to_dict(),
        )
        print(
            f"LORA_ADAPTER {ckpt_path} bytes={adapter_meta['bytes']} "
            f"sha256={adapter_meta['sha256']}"
        )
    else:
        ckpt_path = out_dir / "ckpt.pt"
        save_checkpoint(
            ckpt_path, base_model, optimizer, step=stats["steps"], cfg=cfg,
            manifest_sha256=manifest_sha, tokenizer_sha256=tok_sha,
        )
    (out_dir / "config.yaml").write_text(Path(args.config).read_text(encoding="utf-8"))

    metrics = {
        "steps": stats["steps"],
        "first_loss": stats["first_loss"],
        "final_loss": stats["final_loss"],
        "loss_mean": stats["loss_mean"],
    }
    if dev_pairs is not None and stats.get("last_val"):
        metrics["dev"] = dict(stats["last_val"])
    if not args.no_heldout:
        if dev_pairs is None:
            held = dict(stats.get("last_val") or {})
        else:
            held = evaluate_pairs(
                model, tok, _load_pairs(heldout_file), block_size=cfg.train.block_size,
                batch_size=int(sft_cfg.get("eval_batch_size", 64)), device=device,
            )
        if args.base_heldout_loss and held:
            held["reduction_vs_base_pct"] = 100.0 * (
                1.0 - held["loss"] / float(args.base_heldout_loss)
            )
        metrics["heldout"] = held
    if not args.no_val:
        metrics["val"] = _val_bpb()
    if args.checklist:
        rows = run_checklist(model, tok, load_checklist(args.checklist), device=device)
        metrics["checklist"] = rows
        print("CHECKLIST " + json.dumps(checklist_summary(rows)))
    if not args.no_samples:
        from tinyllm.sample import generate_samples, write_samples_md

        samples = generate_samples(model, tok, device=device)
        chat_q = "Write a short story about a little cat."
        chat_pids = prompt_ids(tok, chat_q)
        xq = torch.tensor([chat_pids], dtype=torch.long, device=device)
        outs = {}
        for name, temp, top_p in (("greedy", 0.0, None), ("sample_T1.0_topp0.9", 1.0, 0.9)):
            ids = model.generate(
                xq, max_new_tokens=128, temperature=temp, top_p=top_p, seed=9999,
                use_cache=True, eos_id=EOS_ID,
            )
            outs[name] = tok.decode(ids[0].tolist())
        samples.append({"prompt": f"User: {chat_q}", "outputs": outs})
        write_samples_md(
            out_dir / "samples.md",
            {"config": args.config, "ckpt": str(ckpt_path), "lambda_mix": lam},
            samples,
        )
    header = {
        "name": cfg.name,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dtype": "bf16 autocast, fp32 loss" if device.type == "cuda" else "fp32 (cpu)",
        "torch": torch.__version__,
        "config_hash": cfg.config_hash,
        "manifest_sha256": manifest_sha,
        "tokenizer_sha256": tok_sha,
        "init_from": str(init_path),
        "init_ckpt_sha256": init_sha,
        "template_version": sft_block.get("template_version"),
        "template_sha256": sft_block.get("template_sha256"),
        "train_file": str(train_file),
        "train_file_sha256": train_meta["sha256"],
        "pairs": train_meta["pairs"],
        "scored_tokens": train_meta["scored_tokens"],
        "dev_file": str(dev_file) if dev_file else None,
        "heldout_file": str(heldout_file),
        "heldout_file_sha256": (sft_cfg.get("heldout_file_sha256")
                                or (_resolve_entry(manifest, heldout_file) or {}).get("sha256")),
        "lambda_mix": lam,
        "epochs": sft_cfg.get("epochs"),
        "lr": cfg.train.lr,
        "warmup_iters": cfg.train.warmup_iters,
        "seed": cfg.train.seed,
        "base_heldout_loss": args.base_heldout_loss,
        "baseline_val_bpb": float(sft_cfg.get("baseline_val_bpb", 0.436430)),
        "compile": bool(args.compile),
        "train_wall_s": round(train_wall, 1),
        "mask_rule": "labels=-1 on prompt (incl. Assistant: role pieces); story+EOS scored",
    }
    if lora_stats is not None:
        header.update({
            "checkpoint_kind": "lora_adapter",
            "adapter_file": str(ckpt_path),
            "adapter_sha256": adapter_meta["sha256"],
            "adapter_bytes": adapter_meta["bytes"],
            "lora_rank": lora_stats["rank"],
            "lora_alpha": lora_stats["alpha"],
            "lora_dropout": lora_stats["dropout"],
            "lora_targets": "/".join(lora_stats["targets"]),
            "lora_modules": lora_stats["modules"],
            "lora_trainable_params": lora_stats["trainable_params"],
            "lora_total_params": lora_stats["total_params"],
            "lora_trainable_fraction": round(lora_stats["trainable_fraction"], 8),
        })
    else:
        header["checkpoint_kind"] = "full"
    report_path = Path(args.report) if args.report else out_dir / "report.md"
    write_report(report_path, header, metrics)
    print(f"CONFIG_HASH {cfg.config_hash}")
    print(f"SFT_FINAL_LOSS {stats['final_loss']:.6f}")
    if metrics.get("dev"):
        print(f"DEV_LOSS {metrics['dev']['loss']:.6f} ppl {metrics['dev']['ppl']:.4f}")
    if metrics.get("heldout"):
        print(f"HELDOUT_LOSS {metrics['heldout']['loss']:.6f} "
              f"ppl {metrics['heldout']['ppl']:.4f}")
    if metrics.get("val"):
        print(
            f"VAL_BPB {metrics['val']['bpb']:.6f} "
            f"DELTA_FORGET {metrics['val']['delta_bpb']:+.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
