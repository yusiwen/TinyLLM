"""Sampling: fixed prompt pack (greedy + T=1/top_p=0.9), samples.md, memorization probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tinyllm.model import Llama
from tinyllm.tokenizer import BOS_ID, EOS_ID, Tokenizer, sha256_file

SAMPLE_PROMPTS = [
    "Once upon a time",
    "One day, a little girl",
    "There was a small cat named",
    "The little boy went to the",
    "In a big forest, a happy",
    "Tim and Sue wanted to",
]
SAMPLE_DECODERS = (("greedy", 0.0, None), ("sample_T1.0_topp0.9", 1.0, 0.9))


def generate_samples(
    model: Llama,
    tokenizer,
    *,
    prompts: list[str] | None = None,
    max_new_tokens: int = 128,
    device: torch.device | str = "cpu",
    seed: int = 1234,
) -> list[dict]:
    """6 prompts x 2 decoders (greedy, T=1.0 / top_p=0.9), fixed seed per prompt."""
    prompts = SAMPLE_PROMPTS if prompts is None else prompts
    device = torch.device(device)
    out: list[dict] = []
    for i, prompt in enumerate(prompts):
        prompt_ids = [BOS_ID, *tokenizer.encode(prompt)]
        x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        row = {"prompt": prompt, "outputs": {}}
        for j, (name, temp, top_p) in enumerate(SAMPLE_DECODERS):
            ids = model.generate(
                x,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                top_p=top_p,
                seed=seed + 10 * i + j,
                use_cache=True,
                eos_id=EOS_ID,
            )
            row["outputs"][name] = tokenizer.decode(ids[0].tolist())
        out.append(row)
    return out


def write_samples_md(path: str | Path, header: dict, samples: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Samples", ""] + [f"- {k}: {v}" for k, v in header.items()] + [""]
    for i, row in enumerate(samples):
        lines += [f"## {i + 1}. `{row['prompt']}`", ""]
        for name, text in row["outputs"].items():
            lines += [f"### {name}", "", "```text", text, "```", ""]
    path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- memorization probe


def _ngram_hashes(tokens: np.ndarray, n: int) -> np.ndarray:
    """Rolling polynomial hash (uint64 wrapping) of every n-gram: shape [len(tokens)-n+1]."""
    t = len(tokens) - n + 1
    if t <= 0:
        return np.zeros(0, dtype=np.uint64)
    base = np.uint64(1000003)
    h = np.zeros(t, dtype=np.uint64)
    tok = tokens.astype(np.uint64, copy=False)
    for k in range(n):
        h = h * base + tok[k : k + t]
    return h


def longest_train_match(sample_ids: list[int], train_tokens: np.ndarray, n: int = 8) -> int:
    """Longest contiguous match (>= n tokens) of `sample_ids` inside `train_tokens`; 0 if < n.

    Special ids (<= EOS, i.e. BOS/EOS) are dropped from the sample first so document-boundary
    tokens cannot create trivial matches.
    """
    kept = [int(x) for x in sample_ids if int(x) > EOS_ID]
    samples = np.asarray(kept, dtype=np.uint64)
    if len(samples) < n or len(train_tokens) < n:
        return 0
    q_hashes = _ngram_hashes(samples, n)
    q_pos_by_hash: dict[int, list[int]] = {}
    for pos, h in enumerate(q_hashes.tolist()):
        q_pos_by_hash.setdefault(h, []).append(pos)
    q_arr = np.fromiter(q_pos_by_hash.keys(), dtype=np.uint64)
    n_train = len(train_tokens)
    best = 0
    chunk = 8_000_000
    for start in range(0, n_train - n + 1, chunk):
        seg = np.asarray(train_tokens[start : start + chunk + n - 1], dtype=np.uint64)
        h = _ngram_hashes(seg, n)
        hits = np.nonzero(np.isin(h, q_arr))[0]
        for pos in hits.tolist():
            t_pos = start + pos
            for s_pos in q_pos_by_hash[int(h[pos])]:
                if not np.array_equal(samples[s_pos : s_pos + n], seg[pos : pos + n]):
                    continue
                left = 0
                while (
                    s_pos - left > 0
                    and t_pos - left > 0
                    and samples[s_pos - left - 1] == train_tokens[t_pos - left - 1]
                ):
                    left += 1
                right = n
                while (
                    s_pos + right < len(samples)
                    and t_pos + right < n_train
                    and samples[s_pos + right] == train_tokens[t_pos + right]
                ):
                    right += 1
                best = max(best, right + left)
    return best


def memorization_probe(
    token_sequences: list[list[int]], train_tokens: np.ndarray, n: int = 8
) -> dict:
    matches = [longest_train_match(seq, train_tokens, n=n) for seq in token_sequences]
    matched = [m for m in matches if m >= n]
    return {
        "n": n,
        "samples": len(matches),
        "matches_ge_n": len(matched),
        "max_match": max(matches) if matches else 0,
        "mean_match_ge_n": (sum(matched) / len(matched)) if matched else 0.0,
        "per_sample": matches,
    }


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate samples from a checkpoint.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--probe-train-bin", default=None, help="train.bin for the memorization probe")
    ap.add_argument("--probe-n", type=int, default=8)
    ap.add_argument("--probe-samples", type=int, default=6)
    args = ap.parse_args(argv)

    from tinyllm.config import load_config
    from tinyllm.train import seed_everything

    cfg = load_config(args.config)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    seed_everything(cfg.train.seed)
    model = Llama(cfg).to(device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    tokenizer = Tokenizer.load(args.tokenizer)

    samples = generate_samples(
        model, tokenizer, max_new_tokens=args.max_new_tokens, device=device, seed=args.seed
    )
    payload: dict = {
        "config_hash": cfg.config_hash,
        "ckpt_sha256": sha256_file(args.ckpt),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "device": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "samples": samples,
    }
    if args.probe_train_bin:
        train_tokens = np.memmap(args.probe_train_bin, dtype=np.uint16, mode="r")
        seqs = []
        for row in samples[: args.probe_samples]:
            text = row["outputs"][list(row["outputs"])[0]]
            seqs.append(tokenizer.encode(text))
        payload["memorization_probe"] = memorization_probe(seqs, train_tokens, n=args.probe_n)
    print(json.dumps(payload, indent=2))
    if args.out:
        write_samples_md(
            args.out,
            {
                "config_hash": payload["config_hash"],
                "ckpt_sha256": payload["ckpt_sha256"],
                "device": payload["device"],
                "dtype": "fp32 sampling from bf16-trained weights",
                "torch": f"{payload['torch']} (cu{payload['cuda']})",
            },
            samples,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

