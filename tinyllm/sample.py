"""Sampling: fixed prompt pack (greedy + T=1/top_p=0.9) and prompt-prefix generation."""

from __future__ import annotations

import argparse
import json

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
        for name, temp, top_p in SAMPLE_DECODERS:
            ids = model.generate(
                x,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                top_p=top_p,
                seed=seed + i,
                use_cache=True,
                eos_id=EOS_ID,
            )
            row["outputs"][name] = tokenizer.decode(ids[0].tolist())
        out.append(row)
    return out


def main(argv: list[str] | None = None) -> int:
    from tinyllm.config import load_config
    from tinyllm.train import seed_everything

    ap = argparse.ArgumentParser(description="Generate samples from a checkpoint.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args(argv)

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
    payload = {
        "config_hash": cfg.config_hash,
        "ckpt_sha256": sha256_file(args.ckpt),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "device": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "samples": samples,
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
