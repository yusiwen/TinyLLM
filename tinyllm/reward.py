"""Phase 3 reward model + shared preference evaluation utilities (PLAN section 15.5).

Bradley-Terry reward head on the S2 Llama backbone. The module also carries the
shared helpers used by DPO/GRPO/PPO: pair encoding, preference metrics, retention
checks (SFT held-out pair loss, story val bpb, checklist, length guard) and the
non-learned baselines.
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
import torch.nn as nn
import torch.nn.functional as F
import yaml

from tinyllm.anchor import SFTAnchor, load_dev_baseline
from tinyllm.config import Config
from tinyllm.data import TokenizedSplit
from tinyllm.lr import lr_at
from tinyllm.model import Llama
from tinyllm.sft import (
    DEFAULT_BLOCK_SIZE,
    evaluate_pairs,
    load_checklist,
    template_sha256,
    turn_ids,
)
from tinyllm.tokenizer import EOS_ID, Tokenizer, sha256_file
from tinyllm.train import (
    autocast_policy,
    configure_device_fallbacks,
    init_from_checkpoint,
    load_checkpoint,
    seed_everything,
)

SFT_HELDOUT_LOSS_S2 = 0.947252
VAL_BPB_BASE = 0.385989918
VAL_BPB_S2 = 0.397011
CHECKLIST_PATH = "configs/sft-checklist.yaml"
PREF_HELDOUT_PATH = "data/processed/pref_heldout.jsonl"
SFT_HELDOUT_PATH = "data/processed/sft_heldout_100k.jsonl"


# --------------------------------------------------------------------------- pairs / models


def load_pairs(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def pair_example(
    tok: Tokenizer, question: str, response: str, block_size: int = DEFAULT_BLOCK_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-width (x, labels) for one prompt+response; prompt masked with -1."""
    p_ids, r_ids = turn_ids(tok, question, response)
    seq = p_ids + r_ids
    if len(seq) > block_size:
        raise ValueError(f"pair is {len(seq)} tokens > block_size {block_size}")
    x = np.full(block_size, 0, dtype=np.int64)
    labels = np.full(block_size, -1, dtype=np.int64)
    x[: len(seq)] = seq
    labels[: len(seq)] = seq
    labels[: len(p_ids)] = -1
    return x, labels


class RewardModel(nn.Module):
    """S2 Llama backbone plus a scalar head (linear last-token by default).

    Optional Recipe C frozen-backbone heads: ``pool`` selects the last scored
    hidden state (``last``), the masked mean over scored response positions
    (``mean``), their concatenation (``last_mean``), or the three-view
    concatenation of response last, response mean and prompt last
    (``last_mean_prompt``); ``head_type="mlp"`` replaces the linear head with
    Linear(in, hidden) -> GELU -> Linear(hidden, 1). Recipe I adds
    ``head_type="multi"``: a shared backbone with a linear head on the response
    last state plus an MLP head on last+mean, whose scores are averaged.
    The default path keeps the legacy ``head.weight`` state dict.
    """

    def __init__(
        self,
        cfg: Config,
        *,
        head_type: str = "linear",
        pool: str = "last",
        head_hidden: int = 256,
    ):
        super().__init__()
        if head_type not in {"linear", "mlp", "multi"}:
            raise ValueError(f"unknown head_type {head_type!r}")
        if pool not in {"last", "mean", "last_mean", "last_mean_prompt"}:
            raise ValueError(f"unknown pool {pool!r}")
        if head_type == "multi" and pool != "last_mean":
            raise ValueError("head_type='multi' requires pool='last_mean'")
        self.cfg = cfg
        self.head_type = head_type
        self.pool = pool
        self.head_hidden = int(head_hidden)
        self.llama = Llama(cfg)
        if head_type == "multi":
            self.head = nn.Linear(cfg.model.d_model, 1, bias=False)
            nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
            self.mlp = nn.Sequential(
                nn.Linear(cfg.model.d_model * 2, self.head_hidden),
                nn.GELU(),
                nn.Linear(self.head_hidden, 1),
            )
        else:
            feat_dim = cfg.model.d_model * (
                3 if pool == "last_mean_prompt" else 2 if pool == "last_mean" else 1
            )
            if head_type == "linear":
                self.head = nn.Linear(feat_dim, 1, bias=False)
                nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
            else:
                self.mlp = nn.Sequential(
                    nn.Linear(feat_dim, self.head_hidden),
                    nn.GELU(),
                    nn.Linear(self.head_hidden, 1),
                )

    def head_meta(self) -> dict:
        return {
            "head_type": self.head_type,
            "pool": self.pool,
            "head_hidden": self.head_hidden,
        }

    def _views(
        self, x: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, _, hidden = self.llama(x, return_hidden=True)
        mask = labels != -1
        positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        last = torch.where(mask, positions, torch.full_like(positions, -1)).max(dim=1).values
        if bool((last < 0).any()):
            raise ValueError("row has no scored tokens")
        b = torch.arange(x.shape[0], device=x.device)
        last_vec = hidden[b, last].float()
        m = mask.float()
        denom = m.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_vec = (hidden.float() * m.unsqueeze(-1)).sum(dim=1) / denom
        first = torch.where(
            mask, positions, torch.full_like(positions, x.shape[1])
        ).min(dim=1).values
        prompt_idx = (first - 1).clamp(min=0)
        prompt_vec = hidden[b, prompt_idx].float()
        return last_vec, mean_vec, prompt_vec

    def _features(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        last_vec, mean_vec, prompt_vec = self._views(x, labels)
        if self.pool == "last":
            return last_vec
        if self.pool == "mean":
            return mean_vec
        if self.pool == "last_mean":
            return torch.cat([last_vec, mean_vec], dim=-1)
        return torch.cat([last_vec, mean_vec, prompt_vec], dim=-1)

    def score(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Scalar reward per row at the last scored (response EOS) position."""
        if self.head_type == "multi":
            last_vec, mean_vec, _ = self._views(x, labels)
            s_last = self.head(last_vec).squeeze(-1)
            s_mlp = self.mlp(torch.cat([last_vec, mean_vec], dim=-1)).squeeze(-1)
            return 0.5 * (s_last + s_mlp)
        vec = self._features(x, labels)
        if self.head_type == "linear":
            return self.head(vec).squeeze(-1)
        return self.mlp(vec).squeeze(-1)


def configure_trainable(
    model: RewardModel, *, freeze_backbone: bool = False, unfreeze_last_n: int = 0
) -> int:
    """Freeze the backbone, then optionally unfreeze the last n transformer blocks."""
    if not freeze_backbone:
        return 0
    for p in model.llama.parameters():
        p.requires_grad_(False)
    n = min(max(int(unfreeze_last_n), 0), len(model.llama.blocks))
    if n > 0:
        for blk in model.llama.blocks[-n:]:
            for p in blk.parameters():
                p.requires_grad_(True)
    return n


def build_reward_optimizer(
    model: RewardModel, cfg: Config, *, head_lr: float | None = None
) -> torch.optim.AdamW:
    """AdamW with optional separate head learning rate (Recipe I).

    Backbone parameters keep ``cfg.train.lr``; head parameters (``head``/``mlp``)
    get ``head_lr`` via a per-group ``lr_scale`` (the trainer multiplies the
    scheduled backbone lr by this scale). Falls back to legacy groups if no
    head_lr is requested.
    """
    if not head_lr:
        from tinyllm.train import build_optimizer

        return build_optimizer(model, cfg)
    t = cfg.train
    head_ids = set()
    for attr in ("head", "mlp"):
        mod = getattr(model, attr, None)
        if mod is not None:
            head_ids.update(id(p) for p in mod.parameters())
    buckets: dict[tuple[bool, bool], list[torch.nn.Parameter]] = {}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        key = (id(p) in head_ids, p.dim() >= 2)
        buckets.setdefault(key, []).append(p)
    scale = float(head_lr) / float(t.lr)
    groups = []
    for (is_head, decay), params in buckets.items():
        if not params:
            continue
        groups.append(
            {
                "params": params,
                "weight_decay": t.weight_decay if decay else 0.0,
                "lr_scale": scale if is_head else 1.0,
            }
        )
    return torch.optim.AdamW(groups, lr=t.lr, betas=(t.beta1, t.beta2))


def load_reward_model(
    cfg: Config,
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    expected_tokenizer_sha256: str | None = None,
) -> RewardModel:
    payload = torch.load(path, map_location="cpu")
    meta = payload.get("reward_head") or {}
    if not isinstance(meta, dict):
        meta = {}
    model = RewardModel(
        cfg,
        head_type=str(meta.get("head_type", "linear")),
        pool=str(meta.get("pool", "last")),
        head_hidden=int(meta.get("head_hidden", 256)),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if expected_tokenizer_sha256 and payload.get("tokenizer_sha256") not in (
        None,
        expected_tokenizer_sha256,
    ):
        raise ValueError("reward checkpoint tokenizer_sha256 mismatch")
    return model.to(torch.device(device))


def save_reward_checkpoint(
    path: str | Path,
    model: RewardModel,
    *,
    step: int,
    cfg: Config,
    manifest_sha256: str,
    tokenizer_sha256: str,
    extra: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": 1,
        "kind": "reward",
        "config": cfg.to_dict(),
        "config_hash": cfg.config_hash,
        "step": step,
        "seed": cfg.train.seed,
        "manifest_sha256": manifest_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "model_state_dict": model.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


# --------------------------------------------------------------------------- metrics / baselines


def pref_accuracy(chosen_scores: np.ndarray, rejected_scores: np.ndarray) -> dict:
    """Pairwise accuracy with half credit for ties; per-row arrays."""
    c = np.asarray(chosen_scores, dtype=np.float64)
    r = np.asarray(rejected_scores, dtype=np.float64)
    wins = float((c > r).sum())
    ties = float((c == r).sum())
    total = len(c)
    return {
        "accuracy": (wins + 0.5 * ties) / total if total else float("nan"),
        "wins": int(wins),
        "ties": int(ties),
        "pairs": total,
        "margin_mean": float((c - r).mean()) if total else float("nan"),
    }


def pref_metrics(
    chosen_scores: np.ndarray, rejected_scores: np.ndarray, families: list[str]
) -> dict:
    out = pref_accuracy(chosen_scores, rejected_scores)
    by_family = {}
    for fam in sorted(set(families)):
        idx = [i for i, f in enumerate(families) if f == fam]
        by_family[fam] = pref_accuracy(
            np.asarray(chosen_scores)[idx], np.asarray(rejected_scores)[idx]
        )
    out["families"] = by_family
    out["margin_std"] = (
        float(np.std(np.asarray(chosen_scores) - np.asarray(rejected_scores)))
        if len(chosen_scores)
        else float("nan")
    )
    return out


def _words(text: str) -> set[str]:
    import re

    return set(re.findall(r"[a-z0-9]+", text.lower()))


def subject_overlap(question: str, response: str, stop: set[str] | None = None) -> float:
    q = _words(question)
    if stop:
        q -= stop
    r = _words(response)
    return float(len(q & r))


def length_heuristic(pairs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Higher score = longer response; exact tie on shuffle/swap pairs."""
    return (
        np.asarray([p["chosen_tokens"] for p in pairs], dtype=np.float64),
        np.asarray([p["rejected_tokens"] for p in pairs], dtype=np.float64),
    )


def overlap_heuristic(pairs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([subject_overlap(p["question"], p["chosen"]) for p in pairs]),
        np.asarray([subject_overlap(p["question"], p["rejected"]) for p in pairs]),
    )


@torch.no_grad()
def mean_response_nll(
    model: Llama,
    tok: Tokenizer,
    items: list[tuple[str, str]],
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Mean response CE (nats/token) per (question, response) item; lower is better."""
    model.eval()
    device = torch.device(device)
    out: list[float] = []
    xs, ls = [], []

    def flush() -> None:
        if not xs:
            return
        x = torch.tensor(np.stack(xs), device=device)
        labels = torch.tensor(np.stack(ls), device=device)
        logits, _, _ = model(x)
        logits = logits[:, :-1].float()
        targets = labels[:, 1:].long()
        mask = targets != -1
        vocab = logits.shape[-1]
        ce = F.cross_entropy(
            logits.reshape(-1, vocab),
            targets.reshape(-1),
            ignore_index=-1,
            reduction="none",
        ).reshape(targets.shape)
        row_sum = (ce * mask).sum(dim=1)
        row_cnt = mask.sum(dim=1).clamp(min=1)
        out.extend((row_sum / row_cnt).tolist())
        xs.clear()
        ls.clear()

    for q, r in items:
        x, labels = pair_example(tok, q, r, block_size)
        xs.append(x)
        ls.append(labels)
        if len(xs) >= batch_size:
            flush()
    flush()
    return np.asarray(out, dtype=np.float64)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return float("nan")

    def ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        out = np.empty(len(v), dtype=np.float64)
        out[order] = np.arange(len(v), dtype=np.float64)
        # average ranks for ties
        _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
        if (counts > 1).any():
            for i, c in enumerate(counts):
                if c > 1:
                    idx = np.where(inv == i)[0]
                    out[idx] = out[idx].mean()
        return out

    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


# --------------------------------------------------------------------------- retention


def _run_checklist_safe(
    model: Llama,
    tok: Tokenizer,
    items: list[dict],
    *,
    device: torch.device,
    budget: int = 512,
) -> list[dict]:
    """Greedy checklist with a prompt-length-aware budget (<= max_seq_len - prompt)."""
    from tinyllm.sft import prompt_ids

    rows = []
    for item in items:
        prompt = prompt_ids(tok, item["prompt"])
        max_new = max(1, min(budget, model.cfg.max_seq_len - len(prompt)))
        x = torch.tensor([prompt], dtype=torch.long, device=device)
        ids = model.generate(x, max_new_tokens=max_new, temperature=0.0, eos_id=EOS_ID)
        new = ids[0, len(prompt) :].tolist()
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


def _checklist_ids_length(rows: list[dict], tok: Tokenizer) -> float:
    lengths = [len(tok.encode(r["output"])) for r in rows]
    return float(np.mean(lengths)) if lengths else float("nan")


@torch.no_grad()
def _greedy_text_lengths(
    model: Llama,
    tok: Tokenizer,
    questions: list[str],
    *,
    device: torch.device,
    max_new_tokens: int = 192,
) -> list[int]:
    from tinyllm.sft import prompt_ids

    model.eval()
    lengths = []
    for q in questions:
        p = prompt_ids(tok, q)
        x = torch.tensor([p], dtype=torch.long, device=device)
        ids = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.0, eos_id=EOS_ID)
        new = ids[0, len(p) :].tolist()
        if EOS_ID in new:
            new = new[: new.index(EOS_ID)]
        lengths.append(len(tok.encode(tok.decode(new).strip())))
    return lengths


def sft_retention(
    model: Llama,
    tok: Tokenizer,
    cfg: Config,
    data_dir: Path,
    manifest_path: Path,
    *,
    device: torch.device,
    eval_batch_size: int = 64,
    checklist_path: str = CHECKLIST_PATH,
    pref_heldout_path: str = PREF_HELDOUT_PATH,
    include_generation: bool = True,
) -> dict:
    """Retention ruler shared by every Phase 3 arm (PLAN 15.4)."""
    data_dir = Path(data_dir)
    root = Path(__file__).resolve().parents[1]
    heldout_path = data_dir / "processed" / "sft_heldout_100k.jsonl"
    held = evaluate_pairs(
        model,
        tok,
        load_pairs(heldout_path),
        block_size=cfg.train.block_size,
        batch_size=eval_batch_size,
        device=device,
    )
    from tinyllm.evaluate import add_bpb, evaluate_tokens, split_meta_from_manifest

    val_split = TokenizedSplit(
        data_dir / "tokenized" / "tok2048" / "val.bin",
        data_dir / "tokenized" / "tok2048" / "val.offsets.npy",
    )
    vres = evaluate_tokens(
        model,
        val_split,
        block_size=cfg.train.block_size,
        batch_size=eval_batch_size,
        device=device,
    )
    vmeta = split_meta_from_manifest(manifest_path, cfg.model.vocab_size, "val")
    vres = add_bpb(vres, vmeta["tokens"], vmeta["bytes"])
    out: dict = {
        "sft_heldout_loss": held["loss"],
        "sft_heldout_ppl": held["ppl"],
        "sft_heldout_pairs": held["n_pairs"],
        "val_bpb": vres["bpb"],
        "val_loss": vres["loss"],
        "delta_forget_vs_base": vres["bpb"] - VAL_BPB_BASE,
        "delta_vs_s2": vres["bpb"] - VAL_BPB_S2,
        "sft_heldout_limit_1p05x": 1.05 * SFT_HELDOUT_LOSS_S2,
        "val_bpb_limit": 0.405990,
    }
    if include_generation:
        cpath = Path(checklist_path)
        if not cpath.is_absolute():
            cpath = root / cpath
        items = load_checklist(cpath)
        rows = _run_checklist_safe(model, tok, items, device=device)
        passed = sum(1 for r in rows if r["pass"])
        out["checklist_passed"] = passed
        out["checklist_total"] = len(rows)
        out["checklist_rows"] = rows
        out["checklist_mean_tokens"] = _checklist_ids_length(rows, tok)
        ph_path = Path(pref_heldout_path)
        if not ph_path.is_absolute():
            ph_path = root / ph_path
        if ph_path.exists():
            qs = [p["question"] for p in load_pairs(ph_path)[:16]]
            lens = _greedy_text_lengths(model, tok, qs, device=device, max_new_tokens=192)
            out["heldout16_mean_tokens"] = float(np.mean(lens))
            out["heldout16_lengths"] = lens
    return out


# --------------------------------------------------------------------------- report


def write_md_report(
    path: str | Path, title: str, header: dict, sections: list[tuple[str, str]]
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    lines += [f"- {k}: {v}" for k, v in header.items()]
    for heading, body in sections:
        lines += ["", f"## {heading}", "", body.rstrip()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _md_table(rows: list[dict], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in columns) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- training CLI


def load_phase_config(path: str | Path, block_key: str) -> tuple[Config, dict]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = Config.from_dict({"name": raw["name"], "model": raw["model"], "train": raw["train"]})
    return cfg, dict(raw.get(block_key) or {})


def _manifest_entry(manifest: dict, block: str, part: str, path: Path) -> dict | None:
    """Find a manifest entry for `path` in the preferred block or any other block.

    Recipe J records expanded pref files in `pref_50k` while the old Phase-3
    `pref` block stays untouched, so look up `part` by file path across blocks.
    """
    candidates = [manifest.get(block) or {}]
    candidates.extend(
        value for key, value in manifest.items() if key != block and isinstance(value, dict)
    )
    for candidate in candidates:
        info = candidate.get(part)
        if isinstance(info, dict) and info.get("file") == str(path):
            return info
    return None


def _common_header(
    *,
    name: str,
    device: torch.device,
    cfg: Config,
    config_path: Path,
    manifest_sha: str,
    tok_sha: str,
    init_path: str | None,
    init_sha: str | None,
    template_sha: str,
    extra: dict | None = None,
) -> dict:
    h = {
        "name": name,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dtype": "bf16 autocast, fp32 loss" if device.type == "cuda" else "fp32 (cpu)",
        "torch": torch.__version__,
        "config_hash": cfg.config_hash,
        "config_file_sha256": sha256_file(config_path),
        "manifest_sha256": manifest_sha,
        "tokenizer_sha256": tok_sha,
        "init_from": init_path,
        "init_ckpt_sha256": init_sha,
        "template_version": 1,
        "template_sha256": template_sha,
        "seed": cfg.train.seed,
    }
    if extra:
        h.update(extra)
    return h


def evaluate_pref_pairs(
    model: nn.Module,
    tok: Tokenizer,
    pairs: list[dict],
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    batch_size: int = 64,
    device: torch.device,
    is_reward: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Score chosen/rejected for a reward model or plain Llama (mean NLL baseline)."""
    if is_reward:
        model.eval()
        chosen, rejected = [], []
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            xs, ls = [], []
            for p in chunk:
                x, labels = pair_example(tok, p["question"], p["chosen"], block_size)
                xs.append(x)
                ls.append(labels)
            x = torch.tensor(np.stack(xs), device=device)
            labels = torch.tensor(np.stack(ls), device=device)
            with (
                torch.autocast(device.type, dtype=torch.bfloat16)
                if device.type == "cuda"
                else contextlib.nullcontext()
            ):
                scores = model.score(x, labels)
            chosen.extend(scores.float().cpu().tolist())
            xs, ls = [], []
            for p in chunk:
                x, labels = pair_example(tok, p["question"], p["rejected"], block_size)
                xs.append(x)
                ls.append(labels)
            x = torch.tensor(np.stack(xs), device=device)
            labels = torch.tensor(np.stack(ls), device=device)
            with (
                torch.autocast(device.type, dtype=torch.bfloat16)
                if device.type == "cuda"
                else contextlib.nullcontext()
            ):
                scores = model.score(x, labels)
            rejected.extend(scores.float().cpu().tolist())
        return np.asarray(chosen), np.asarray(rejected)
    items = []
    for p in pairs:
        items.append((p["question"], p["chosen"]))
        items.append((p["question"], p["rejected"]))
    nll = mean_response_nll(
        model, tok, items, block_size=block_size, batch_size=batch_size, device=device
    )
    return -nll[0::2], -nll[1::2]  # higher score = lower NLL


def _train_reward(args) -> int:
    from tinyllm.sft import epoch_batches

    config_path = Path(args.config)
    cfg, rcfg = load_phase_config(config_path, "reward")
    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tok = Tokenizer.load(data_dir / "tok2048.model")
    tok_sha = sha256_file(data_dir / "tok2048.model")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    train_file = Path(rcfg["train_file"])
    heldout_file = Path(rcfg["heldout_file"])
    dev_file = Path(rcfg.get("dev_file", "")) if rcfg.get("dev_file") else None
    required = [train_file, *([dev_file] if dev_file else [])]
    if not args.dev_only:
        required.append(heldout_file)
    for f in required:
        if not f.exists():
            raise SystemExit(f"{f} missing: run scripts/build_pref_data.py")
    records = [("train", train_file), ("dev", dev_file)] + (
        [("heldout", heldout_file)] if not args.dev_only else []
    )
    for block_part, f in records:
        if f is None:
            continue
        info = _manifest_entry(manifest, "pref", block_part, f)
        if info is None:
            raise SystemExit(f"{f} not recorded in manifest pref block")
        if sha256_file(f) != info["sha256"]:
            raise SystemExit(f"{f}: sha256 differs from manifest")
    train_pairs = load_pairs(train_file)
    dev_pairs = load_pairs(dev_file) if dev_file else []
    heldout_pairs = [] if args.dev_only else load_pairs(heldout_file)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"SDPA_BACKEND {configure_device_fallbacks(device)}", flush=True)
    seed_everything(cfg.train.seed)
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)

    head_type = str(rcfg.get("head_type", "linear"))
    pool = str(rcfg.get("pool", "last"))
    head_hidden = int(rcfg.get("head_hidden", 256))
    model = RewardModel(
        cfg, head_type=head_type, pool=pool, head_hidden=head_hidden
    ).to(device)
    print(
        f"REWARD_HEAD head_type={head_type} pool={pool} head_hidden={head_hidden}",
        flush=True,
    )
    init_path = args.init_from or rcfg.get("init_from")
    if init_path:
        ckpt = load_checkpoint(init_path, map_location="cpu")
        init_from_checkpoint(model.llama, ckpt, expected_tokenizer_sha256=tok_sha)
        init_sha = sha256_file(init_path)
        print(f"INIT_FROM {init_path} step=0 (weights only, fresh head)", flush=True)
    else:
        init_sha = None
        print("WARNING: random init (no init_from)", flush=True)

    freeze_backbone = bool(rcfg.get("freeze_backbone", False))
    unfreeze_last_n = int(rcfg.get("unfreeze_last_n", 0) or 0)
    if freeze_backbone:
        n_unfrozen = configure_trainable(
            model, freeze_backbone=True, unfreeze_last_n=unfreeze_last_n
        )
        if n_unfrozen > 0:
            print(f"UNFREEZE_LAST_N {n_unfrozen} blocks unfrozen", flush=True)
        print(
            "FREEZE_BACKBONE True: training reward head "
            + (f"+ last {n_unfrozen} blocks " if n_unfrozen else "only ")
            + f"({sum(p.numel() for p in model.parameters() if p.requires_grad)} trainable params)",
            flush=True,
        )
    anchor_weight = float(rcfg.get("anchor_weight", 0.0) or 0.0)
    anchor_file = rcfg.get("anchor_file") if anchor_weight > 0 else None
    anchor_batch = int(rcfg.get("anchor_batch", 8))
    anchor_seed = int(rcfg.get("anchor_seed", cfg.train.seed))
    head_lr_cfg = rcfg.get("head_lr")
    head_lr = float(head_lr_cfg) if head_lr_cfg is not None else None
    family_weights = rcfg.get("family_weights") or None
    if family_weights:
        family_weights = {str(k): float(v) for k, v in family_weights.items()}
        print(f"FAMILY_WEIGHTS {json.dumps(family_weights)}", flush=True)
    if head_lr:
        print(f"HEAD_LR {head_lr}", flush=True)
    anchor_sha = None
    anchor = None
    if anchor_file:
        apath = Path(anchor_file)
        if not apath.exists():
            raise SystemExit(f"{apath} missing for anchor")
        anchor = SFTAnchor(
            apath,
            tok,
            block_size=cfg.train.block_size,
            batch_size=anchor_batch,
            seed=anchor_seed,
        )
        anchor_sha = sha256_file(apath)
        print(
            f"ANCHOR {apath} pairs={len(anchor.pairs)} weight={anchor_weight} batch={anchor_batch}",
            flush=True,
        )

    # Non-learned baselines + S2 likelihood baseline before training starts
    families = [p["family"] for p in heldout_pairs]
    if not args.dev_only:
        len_c, len_r = length_heuristic(heldout_pairs)
        ov_c, ov_r = overlap_heuristic(heldout_pairs)
        with torch.no_grad():
            nll_c, nll_r = evaluate_pref_pairs(
                model.llama,
                tok,
                heldout_pairs,
                block_size=cfg.train.block_size,
                batch_size=int(rcfg.get("eval_batch_size", 64)),
                device=device,
                is_reward=False,
            )
        baselines = {
            "random": 0.5,
            "length": pref_metrics(len_c, len_r, families),
            "subject_overlap": pref_metrics(ov_c, ov_r, families),
            "s2_mean_nll": pref_metrics(nll_c, nll_r, families),
        }
        print(
            "BASELINES "
            + json.dumps(
                {k: (v if isinstance(v, float) else v["accuracy"]) for k, v in baselines.items()}
            ),
            flush=True,
        )
    else:
        baselines = None
        if not dev_pairs:
            raise SystemExit("--dev-only needs reward.dev_file")

    optimizer = build_reward_optimizer(model, cfg, head_lr=head_lr)
    total_steps = int(args.max_steps or cfg.train.iters)
    epochs = int(rcfg.get("epochs", 2))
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
    model.train()
    log_f = open(out_dir / "log.jsonl", "a", encoding="utf-8")
    losses: list[float] = []
    t_start = time.perf_counter()
    eval_interval = max(1, int(cfg.train.eval_interval))
    for step in range(total_steps):
        idx = batches[step]
        xs, ls = [], []
        for i in idx:
            p = train_pairs[int(i)]
            x, labels = pair_example(tok, p["question"], p["chosen"], cfg.train.block_size)
            xs.append(x)
            ls.append(labels)
        for i in idx:
            p = train_pairs[int(i)]
            x, labels = pair_example(tok, p["question"], p["rejected"], cfg.train.block_size)
            xs.append(x)
            ls.append(labels)
        x = torch.tensor(np.stack(xs), device=device)
        labels = torch.tensor(np.stack(ls), device=device)
        lr = lr_at(step, cfg.train.lr, cfg.train.warmup_iters, total_steps, cfg.train.min_lr_ratio)
        for g in optimizer.param_groups:
            g["lr"] = lr * float(g.get("lr_scale", 1.0))
        optimizer.zero_grad(set_to_none=True)
        ctx = (
            torch.autocast(device.type, dtype=dtype)
            if dtype is not None
            else contextlib.nullcontext()
        )
        with ctx:
            scores = model.score(x, labels)
        scores = scores.float()
        r_w, r_l = scores[: len(idx)], scores[len(idx) :]
        pair_losses = F.softplus(-(r_w - r_l))
        if family_weights:
            pw = torch.tensor(
                [
                    float(family_weights.get(train_pairs[int(i)].get("family", ""), 1.0))
                    for i in idx
                ],
                device=device,
                dtype=pair_losses.dtype,
            )
            pw = pw / pw.mean().clamp(min=1e-8)
            bt_loss = (pair_losses * pw).mean()
        else:
            bt_loss = pair_losses.mean()
        anchor_loss_val = None
        loss = bt_loss
        if anchor is not None:
            ax, al = anchor.next_batch(device)
            with ctx:
                _, aloss, _ = model.llama(ax, labels=al)
            loss = bt_loss + anchor_weight * aloss.float()
            anchor_loss_val = float(aloss.detach())
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            )
            optimizer.step()
        lv = float(loss.detach())
        if not math.isfinite(lv):
            raise FloatingPointError(f"non-finite loss at step {step}")
        losses.append(lv)
        row = {
            "step": step,
            "lr": lr,
            "loss": lv,
            "bt_loss": float(bt_loss.detach()),
            "grad_norm": grad_norm,
            "margin": float((r_w - r_l).mean().detach()),
        }
        if anchor_loss_val is not None:
            row["anchor_loss"] = anchor_loss_val
        if (step + 1) % eval_interval == 0 or step == total_steps - 1:
            eval_pairs = dev_pairs if dev_pairs else heldout_pairs
            with torch.no_grad():
                c, r = evaluate_pref_pairs(
                    model,
                    tok,
                    eval_pairs,
                    block_size=cfg.train.block_size,
                    batch_size=int(rcfg.get("eval_batch_size", 64)),
                    device=device,
                )
            m = pref_metrics(c, r, [p["family"] for p in eval_pairs])
            row["eval_accuracy"] = m["accuracy"]
            print(f"STEP {step} loss {lv:.4f} eval_acc {m['accuracy']:.4f}", flush=True)
        if step == 0 or (step + 1) % max(1, cfg.train.log_interval) == 0 or step == total_steps - 1:
            row["elapsed_s"] = max(time.perf_counter() - t_start, 1e-9)
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
    log_f.close()
    train_wall = time.perf_counter() - t_start

    if args.dev_only:
        model.eval()
        with torch.no_grad():
            c, r = evaluate_pref_pairs(
                model,
                tok,
                dev_pairs,
                block_size=cfg.train.block_size,
                batch_size=int(rcfg.get("eval_batch_size", 64)),
                device=device,
            )
        dev_metrics = pref_metrics(c, r, [p["family"] for p in dev_pairs])
        dev_sft_loss = None
        dev_ratio = None
        d_s2 = None
        sft_dev_file = Path(
            rcfg.get("sft_dev_file", "data/processed/sft_dev_100k.jsonl")
        )
        if sft_dev_file.exists():
            with torch.no_grad():
                dev_sft = evaluate_pairs(
                    model.llama,
                    tok,
                    load_pairs(sft_dev_file),
                    block_size=cfg.train.block_size,
                    batch_size=int(rcfg.get("eval_batch_size", 64)),
                    device=device,
                )
            dev_sft_loss = dev_sft["loss"]
            db_path = Path(args.dev_baseline_json)
            if db_path.exists():
                d_s2 = float(load_dev_baseline(db_path)["s2_dev_sft_pair_loss"])
                dev_ratio = dev_sft_loss / d_s2
        dev_acc_min = float(rcfg.get("dev_accuracy_min", 0.70))
        dev_family_min = float(rcfg.get("dev_family_min", 0.60))
        dev_ratio_limit = float(rcfg.get("dev_ratio_limit", 0.0) or 0.0)
        eligible_target = bool(
            dev_metrics["accuracy"] >= dev_acc_min
            and all(v["accuracy"] >= dev_family_min for v in dev_metrics["families"].values())
        )
        eligible_ret = (
            True
            if dev_ratio_limit <= 0
            else bool(dev_ratio is not None and dev_ratio <= dev_ratio_limit)
        )
        result = {
            "mode": "dev-only",
            "steps": total_steps,
            "first_loss": losses[0],
            "final_loss": losses[-1],
            "loss_mean": float(np.mean(losses)),
            "train_wall_s": train_wall,
            "freeze_backbone": freeze_backbone,
            "unfreeze_last_n": unfreeze_last_n,
            "reward_head": model.head_meta(),
            "anchor_weight": anchor_weight,
            "anchor_file": str(anchor_file) if anchor_file else None,
            "anchor_batch": anchor_batch,
            "dev": dev_metrics,
            "dev_sft_loss": dev_sft_loss,
            "dev_baseline_s2_loss": d_s2,
            "dev_sft_loss_ratio": dev_ratio,
            "dev_accuracy_min": dev_acc_min,
            "dev_family_min": dev_family_min,
            "dev_ratio_limit": dev_ratio_limit,
            "eligible_target": eligible_target,
            "eligible_retention": eligible_ret,
            "eligible": bool(eligible_target and eligible_ret),
        }
        (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(
            "RECIPE_B_RM_DEV "
            + json.dumps(
                {
                    "dev_accuracy": dev_metrics["accuracy"],
                    "families": {
                        f: round(v["accuracy"], 4) for f, v in dev_metrics["families"].items()
                    },
                    "eligible": result["eligible"],
                    "head_type": head_type,
                    "pool": pool,
                    "head_hidden": head_hidden,
                    "unfreeze_last_n": unfreeze_last_n,
                    "anchor_weight": anchor_weight,
                    "dev_sft_loss_ratio": dev_ratio,
                    "train_wall_s": train_wall,
                }
            ),
            flush=True,
        )
        if bool(rcfg.get("save_dev_ckpt", False)):
            ckpt_path = out_dir / "ckpt.pt"
            save_reward_checkpoint(
                ckpt_path,
                model,
                step=total_steps,
                cfg=cfg,
                manifest_sha256=manifest_sha,
                tokenizer_sha256=tok_sha,
                extra={
                    "train_file": str(train_file),
                    "train_file_sha256": sha256_file(train_file),
                    "kind": "reward-model-dev",
                    "freeze_backbone": freeze_backbone,
                    "unfreeze_last_n": unfreeze_last_n,
                    "reward_head": model.head_meta(),
                    "anchor_weight": anchor_weight,
                    "anchor_file": str(anchor_file) if anchor_file else None,
                    "anchor_file_sha256": anchor_sha,
                    "anchor_batch": anchor_batch,
                },
            )
            (out_dir / "config.yaml").write_text(
                config_path.read_text(encoding="utf-8"), encoding="utf-8"
            )
            print(f"DEV_CKPT {ckpt_path}", flush=True)
        return 0

    ckpt_path = out_dir / "ckpt.pt"
    save_reward_checkpoint(
        ckpt_path,
        model,
        step=total_steps,
        cfg=cfg,
        manifest_sha256=manifest_sha,
        tokenizer_sha256=tok_sha,
        extra={
            "train_file": str(train_file),
            "train_file_sha256": sha256_file(train_file),
            "kind": "reward-model",
            "freeze_backbone": freeze_backbone,
            "unfreeze_last_n": unfreeze_last_n,
            "reward_head": model.head_meta(),
            "anchor_weight": anchor_weight,
            "anchor_file": str(anchor_file) if anchor_file else None,
            "anchor_file_sha256": anchor_sha,
            "anchor_batch": anchor_batch,
        },
    )
    (out_dir / "config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")

    final_model = model
    final_model.eval()
    with torch.no_grad():
        dev_metrics = None
        if dev_pairs:
            c, r = evaluate_pref_pairs(
                final_model,
                tok,
                dev_pairs,
                block_size=cfg.train.block_size,
                batch_size=int(rcfg["eval_batch_size"]),
                device=device,
            )
            dev_metrics = pref_metrics(c, r, [p["family"] for p in dev_pairs])
        c, r = evaluate_pref_pairs(
            final_model,
            tok,
            heldout_pairs,
            block_size=cfg.train.block_size,
            batch_size=int(rcfg["eval_batch_size"]),
            device=device,
        )
        held_metrics = pref_metrics(c, r, families)
        both_chosen = np.concatenate([c, r])  # scores for all heldout responses
        both_len = np.asarray(
            [p["chosen_tokens"] for p in heldout_pairs]
            + [p["rejected_tokens"] for p in heldout_pairs],
            dtype=np.float64,
        )
        len_corr = spearman(both_chosen, both_len)
    best_baseline = max(
        [
            0.5,
            baselines["length"]["accuracy"],
            baselines["subject_overlap"]["accuracy"],
            baselines["s2_mean_nll"]["accuracy"],
        ]
    )
    rm_bar = {
        "overall_ge_0.70": held_metrics["accuracy"] >= 0.70,
        "each_family_ge_0.60": all(
            v["accuracy"] >= 0.60 for v in held_metrics["families"].values()
        ),
        "beats_best_baseline_by_0.05": held_metrics["accuracy"] >= best_baseline + 0.05,
        "best_baseline": best_baseline,
    }
    rm_bar["met"] = all(v for k, v in rm_bar.items() if k != "best_baseline")

    result = {
        "steps": total_steps,
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "loss_mean": float(np.mean(losses)),
        "train_wall_s": train_wall,
        "dev": dev_metrics,
        "heldout": held_metrics,
        "baselines": baselines,
        "length_spearman": len_corr,
        "freeze_backbone": freeze_backbone,
        "unfreeze_last_n": unfreeze_last_n,
        "reward_head": model.head_meta(),
        "anchor_weight": anchor_weight,
        "anchor_file": str(anchor_file) if anchor_file else None,
        "anchor_file_sha256": anchor_sha,
        "anchor_batch": anchor_batch,
        "bar": rm_bar,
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
            "train_file": str(train_file),
            "train_file_sha256": sha256_file(train_file),
            "pairs": len(train_pairs),
            "dev_file": str(dev_file) if dev_file else None,
            "heldout_file": str(heldout_file),
            "heldout_file_sha256": sha256_file(heldout_file),
            "epochs": epochs,
            "lr": cfg.train.lr,
            "warmup_iters": cfg.train.warmup_iters,
            "train_wall_s": round(train_wall, 1),
            "freeze_backbone": freeze_backbone,
            "unfreeze_last_n": unfreeze_last_n,
            "anchor_weight": anchor_weight,
            "anchor_file": str(anchor_file) if anchor_file else None,
            "anchor_batch": anchor_batch,
            "loss": "Bradley-Terry -log sigmoid(r_chosen - r_rejected) + anchor_weight * SFT CE",
            "reward_head": f"{head_type} pool={pool} head_hidden={head_hidden}",
        },
    )
    fam_rows = []
    for fam, m in held_metrics["families"].items():
        bl = baselines["length"]["families"][fam]["accuracy"]
        bo = baselines["subject_overlap"]["families"][fam]["accuracy"]
        bn = baselines["s2_mean_nll"]["families"][fam]["accuracy"]
        fam_rows.append(
            {
                "family": fam,
                "pairs": m["pairs"],
                "accuracy": f"{m['accuracy']:.4f}",
                "margin": f"{m['margin_mean']:+.4f}",
                "length_base": f"{bl:.4f}",
                "overlap_base": f"{bo:.4f}",
                "nll_base": f"{bn:.4f}",
            }
        )
    base_rows = [
        {"baseline": "random", "overall": "0.5000", "notes": "constant guess"},
        {
            "baseline": "length",
            "overall": f"{baselines['length']['accuracy']:.4f}",
            "notes": "higher token count wins; exact ties = 0.5",
        },
        {
            "baseline": "subject_overlap",
            "overall": f"{baselines['subject_overlap']['accuracy']:.4f}",
            "notes": "shared alphabetic words with question; ties = 0.5",
        },
        {
            "baseline": "S2 mean NLL",
            "overall": f"{baselines['s2_mean_nll']['accuracy']:.4f}",
            "notes": "higher score = lower response NLL; ties = 0.5",
        },
        {
            "baseline": "reward model",
            "overall": f"{held_metrics['accuracy']:.4f}",
            "notes": "trained head; ties = 0.5",
        },
    ]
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
            "Dev pairwise accuracy",
            _md_table(
                [
                    {
                        "accuracy": f"{dev_metrics['accuracy']:.4f}" if dev_metrics else "—",
                        "pairs": dev_metrics["pairs"] if dev_metrics else "—",
                        "margin": f"{dev_metrics['margin_mean']:+.4f}" if dev_metrics else "—",
                    }
                ],
                ["accuracy", "pairs", "margin"],
            ),
        ),
        (
            "Held-out pairwise accuracy (reserved rows 5,000–9,999)",
            _md_table(
                [
                    {"metric": "overall accuracy", "value": f"{held_metrics['accuracy']:.4f}"},
                    {
                        "metric": "overall margin",
                        "value": f"{held_metrics['margin_mean']:+.4f} "
                        f"(std {held_metrics['margin_std']:.4f})",
                    },
                    {"metric": "pairs", "value": held_metrics["pairs"]},
                    {
                        "metric": "wins / ties",
                        "value": f"{held_metrics['wins']} / {held_metrics['ties']}",
                    },
                    {"metric": "length–reward Spearman", "value": f"{len_corr:+.4f}"},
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
                    "accuracy",
                    "margin",
                    "length_base",
                    "overlap_base",
                    "nll_base",
                ],
            ),
        ),
        (
            "Non-learned baselines (held-out)",
            _md_table(base_rows, ["baseline", "overall", "notes"]),
        ),
        (
            "Pre-registered bar (PLAN 15.4)",
            _md_table(
                [
                    {"check": "overall >= 0.70", "value": rm_bar["overall_ge_0.70"]},
                    {"check": "every family >= 0.60", "value": rm_bar["each_family_ge_0.60"]},
                    {
                        "check": ">= best baseline + 0.05",
                        "value": rm_bar["beats_best_baseline_by_0.05"],
                    },
                    {"check": "best baseline", "value": f"{best_baseline:.4f}"},
                    {"check": "BAR MET", "value": rm_bar["met"]},
                ],
                ["check", "value"],
            ),
        ),
    ]
    report_path = Path(args.report) if args.report else out_dir / "report.md"
    write_md_report(report_path, "Reward-model report", header, sections)
    print(f"RM_HELDOUT_ACC {held_metrics['accuracy']:.6f}")
    print(f"RM_BAR {'met' if rm_bar['met'] else 'not_met'} best_baseline={best_baseline:.4f}")
    print(f"REPORT {report_path}")
    return 0


def _baseline_only(args) -> int:
    """Record S2 baselines (pref held-out baselines, retention, length guard)."""
    config_path = Path(args.config)
    cfg, rcfg = load_phase_config(config_path, "reward")
    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    tok = Tokenizer.load(data_dir / "tok2048.model")
    tok_sha = sha256_file(data_dir / "tok2048.model")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )
    seed_everything(cfg.train.seed)
    init_path = args.init_from or rcfg.get("init_from")
    model = Llama(cfg).to(device)
    ckpt = load_checkpoint(init_path, map_location="cpu")
    init_from_checkpoint(model, ckpt, expected_tokenizer_sha256=tok_sha)
    model.eval()
    heldout_file = Path(rcfg["heldout_file"])
    heldout_pairs = load_pairs(heldout_file)
    families = [p["family"] for p in heldout_pairs]
    len_c, len_r = length_heuristic(heldout_pairs)
    ov_c, ov_r = overlap_heuristic(heldout_pairs)
    with torch.no_grad():
        nll_c, nll_r = evaluate_pref_pairs(
            model,
            tok,
            heldout_pairs,
            block_size=cfg.train.block_size,
            batch_size=int(rcfg.get("eval_batch_size", 64)),
            device=device,
            is_reward=False,
        )
        ret = sft_retention(
            model,
            tok,
            cfg,
            data_dir,
            manifest_path,
            device=device,
            eval_batch_size=int(rcfg.get("eval_batch_size", 64)),
        )
    out = {
        "checkpoint": init_path,
        "checkpoint_sha256": sha256_file(init_path),
        "pref_heldout": {
            "length": pref_metrics(len_c, len_r, families),
            "subject_overlap": pref_metrics(ov_c, ov_r, families),
            "s2_mean_nll": pref_metrics(nll_c, nll_r, families),
        },
        "retention": {k: v for k, v in ret.items() if k != "checklist_rows"},
    }
    out_path = (
        Path(args.out_json)
        if args.out_json
        else (Path(args.out_dir or "runs/phase3-baselines") / "baseline.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "length": out["pref_heldout"]["length"]["accuracy"],
                "subject_overlap": out["pref_heldout"]["subject_overlap"]["accuracy"],
                "s2_mean_nll": out["pref_heldout"]["s2_mean_nll"]["accuracy"],
                "retention": {
                    k: out["retention"][k]
                    for k in (
                        "sft_heldout_loss",
                        "val_bpb",
                        "delta_forget_vs_base",
                        "checklist_passed",
                        "checklist_total",
                        "checklist_mean_tokens",
                        "heldout16_mean_tokens",
                    )
                },
            },
            indent=2,
        )
    )
    return 0


def _eval_only(args) -> int:
    """Evaluate a saved reward checkpoint: held-out pref metrics + S2 retention axes."""
    config_path = Path(args.config)
    cfg, rcfg = load_phase_config(config_path, "reward")
    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    tok = Tokenizer.load(data_dir / "tok2048.model")
    tok_sha = sha256_file(data_dir / "tok2048.model")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )
    seed_everything(cfg.train.seed)
    ckpt = args.ckpt or args.init_from
    if not ckpt:
        raise SystemExit("--eval-only needs --ckpt (reward checkpoint)")
    model = load_reward_model(cfg, ckpt, device=device, expected_tokenizer_sha256=tok_sha)
    heldout_pairs = load_pairs(Path(rcfg["heldout_file"]))
    families = [p["family"] for p in heldout_pairs]
    with torch.no_grad():
        c, r = evaluate_pref_pairs(
            model,
            tok,
            heldout_pairs,
            block_size=cfg.train.block_size,
            batch_size=int(rcfg.get("eval_batch_size", 64)),
            device=device,
        )
    held = pref_metrics(c, r, families)
    ret = sft_retention(
        model.llama,
        tok,
        cfg,
        data_dir,
        manifest_path,
        device=device,
        eval_batch_size=int(rcfg.get("eval_batch_size", 64)),
    )
    ret_public = {k: v for k, v in ret.items() if k != "checklist_rows"}
    baseline = None
    bpath = args.baseline_json or rcfg.get("baseline_json")
    if bpath and Path(bpath).exists():
        baseline = json.loads(Path(bpath).read_text(encoding="utf-8"))
    length_ok = {}
    if baseline and baseline.get("retention"):
        base = baseline["retention"]
        rc = ret["checklist_mean_tokens"] / float(base["checklist_mean_tokens"])
        rh = ret["heldout16_mean_tokens"] / float(base["heldout16_mean_tokens"])
        length_ok = {
            "checklist_length_ratio": rc,
            "heldout16_length_ratio": rh,
            "length_guard_met": rc <= 1.10 and rh <= 1.10,
        }
    ret_bar = {
        "sft_heldout_loss_le_0.994615": ret["sft_heldout_loss"] <= 0.994615,
        "val_bpb_le_0.405990": ret["val_bpb"] <= 0.405990,
        "checklist_12_of_12": ret["checklist_passed"] == ret["checklist_total"] == 12,
    }
    if length_ok:
        ret_bar["length_guard_le_1.10x"] = bool(length_ok["length_guard_met"])
    ret_bar["met"] = all(v for k, v in ret_bar.items() if k != "met")
    out = {
        "checkpoint": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "heldout": {k: v for k, v in held.items() if k != "families"},
        "families": {k: v for k, v in held["families"].items()},
        "retention": ret_public,
        "length_checks": length_ok,
        "retention_bar": ret_bar,
    }
    out_path = (
        Path(args.out_json)
        if args.out_json
        else (Path(args.out_dir or "runs/phase3-eval") / "reward_eval.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "heldout_accuracy": round(held["accuracy"], 6),
                "retention": {
                    k: ret_public[k]
                    for k in (
                        "sft_heldout_loss",
                        "val_bpb",
                        "delta_forget_vs_base",
                        "checklist_passed",
                        "checklist_total",
                        "checklist_mean_tokens",
                        "heldout16_mean_tokens",
                    )
                },
                "length_checks": length_ok,
                "retention_bar": ret_bar,
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/reward-d26m-pref.yaml")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument(
        "--dev-only",
        action="store_true",
        help="Recipe B tuning mode: train and report dev pref metrics only",
    )
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--baseline-json", default=None)
    ap.add_argument(
        "--dev-baseline-json",
        default="runs/2026-12-25-recipeB-baselines/dev_baseline.json",
    )
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)
    if args.baseline_only:
        return _baseline_only(args)
    if args.eval_only:
        return _eval_only(args)
    return _train_reward(args)


if __name__ == "__main__":
    raise SystemExit(main())
