from __future__ import annotations

import importlib.util
import struct
import subprocess
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_export_module():
    path = ROOT / "scripts" / "export_bin.py"
    if not path.exists():
        pytest.skip("scripts/export_bin.py not present yet")
    spec = importlib.util.spec_from_file_location("export_bin", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _tiny_cfg():
    from tinyllm.config import Config

    return Config.from_dict(
        {
            "name": "t",
            "model": {
                "d_model": 64,
                "n_layer": 2,
                "n_head": 8,
                "n_kv_heads": 4,
                "vocab_size": 128,
                "multiple_of": 4,
                "tie_embedding": True,
                "dropout": 0.0,
                "max_seq_len": 64,
            },
            "train": {"batch_size": 1, "block_size": 16, "iters": 1, "lr": 1e-3, "warmup_iters": 0},
        }
    )


def test_export_header_and_size(tmp_path):
    exp = _load_export_module()
    from tinyllm.model import Llama

    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = Llama(cfg)
    ckpt = {
        "config": cfg.to_dict(),
        "config_hash": cfg.config_hash,
        "model_state_dict": model.state_dict(),
    }
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(ckpt, ckpt_path)
    out = tmp_path / "model.bin"
    info = exp.export_bin(ckpt_path, out)
    raw = out.read_bytes()
    hdr = struct.unpack("iiiiiii", raw[:28])
    m = cfg.model
    assert hdr == (
        m.d_model, m.hidden_dim, m.n_layer, m.n_head, m.n_kv_heads, m.vocab_size, m.max_seq_len
    )
    n_params = sum(p.numel() for p in model.parameters())
    # export stores one copy of tied embedding + rms weights + rope cos/sin tables
    expected_floats = n_params + m.max_seq_len * m.head_dim
    assert info["floats"] == expected_floats
    assert len(raw) == 28 + 4 * expected_floats
    assert info["sha256"] == __import__("hashlib").sha256(raw).hexdigest()


def _export_tokenizer_bin(tokenizer_path: Path, out: Path) -> None:
    from tinyllm.tokenizer import Tokenizer

    tok = Tokenizer.load(tokenizer_path)
    sp = tok.sp
    tokens = []
    scores = []
    for i in range(len(tok)):
        t = sp.id_to_piece(i)
        s = sp.get_score(i)
        if i == sp.bos_id():
            t = "\n<s>\n"
        elif i == sp.eos_id():
            t = "\n</s>\n"
        t = t.replace("▁", " ")
        b = t.encode("utf-8")
        tokens.append(b)
        scores.append(s)
    max_len = max(len(b) for b in tokens)
    with open(out, "wb") as f:
        f.write(struct.pack("I", max_len))
        for b, s in zip(tokens, scores):
            f.write(struct.pack("fI", s, len(b)))
            f.write(b)


def test_run_c_greedy_matches_sample(tmp_path):
    """Compile the companion llama2.c run.c on the exported C-11M bin and compare greedy text."""
    exp = _load_export_module()
    ckpt = ROOT / "runs" / "2026-04-25-c11m" / "ckpt.pt"
    tok_path = ROOT / "data" / "tok2048.model"
    run_c = Path.home() / "git" / "llama2.c" / "run.c"
    if not (ckpt.exists() and tok_path.exists() and run_c.exists()):
        pytest.skip("C-11M ckpt / tokenizer / llama2.c run.c not available")
    cfg_path = ROOT / "configs" / "c11m.yaml"
    if not cfg_path.exists():
        pytest.skip("c11m config missing")
    model_bin = tmp_path / "c11m.bin"
    exp.export_bin(ckpt, model_bin)
    tok_bin = tmp_path / "tok2048.bin"
    _export_tokenizer_bin(tok_path, tok_bin)
    run_bin = tmp_path / "run"
    cc = subprocess.run(
        ["gcc", "-O3", "-o", str(run_bin), str(run_c), "-lm"], capture_output=True, text=True
    )
    assert cc.returncode == 0, cc.stderr
    r = subprocess.run(
        [str(run_bin), str(model_bin), "-z", str(tok_bin), "-t", "0", "-s", "1",
         "-n", "200", "-i", "Once upon a time"],
        capture_output=True, text=True, timeout=180,
    )
    assert r.returncode == 0, r.stderr
    from tinyllm.config import load_config
    from tinyllm.model import Llama
    from tinyllm.sample import generate_samples
    from tinyllm.tokenizer import Tokenizer
    from tinyllm.train import load_checkpoint, seed_everything

    cfg = load_config(cfg_path)
    seed_everything(cfg.train.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Llama(cfg).to(dev)
    model.load_state_dict(load_checkpoint(ckpt, map_location="cpu")["model_state_dict"])
    model.eval()
    tok = Tokenizer.load(tok_path)
    py = generate_samples(
        model, tok, prompts=["Once upon a time"], max_new_tokens=128, device=dev,
        seed=1234,
    )[0]["outputs"]["greedy"]
    assert len(py) > 200
    assert r.stdout.startswith(py), (r.stdout[:120], py[:120])
