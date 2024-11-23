from __future__ import annotations

import torch
import yaml

from tinyllm.model import Llama
from tinyllm.train import (
    build_optimizer,
    init_from_checkpoint,
    load_checkpoint,
    main,
    save_checkpoint,
    seed_everything,
    train_steps,
)


def _small_model(make_cfg):
    cfg = make_cfg()
    seed_everything(cfg.train.seed)
    model = Llama(cfg)
    return cfg, model


def test_checkpoint_roundtrip_bitwise(make_cfg, tmp_path):
    """T10: save -> load -> identical val loss (bitwise on CPU); header is self-describing."""
    cfg, model = _small_model(make_cfg)
    opt = build_optimizer(model, cfg)
    train_steps(model, opt, cfg, steps=2, device=torch.device("cpu"), synthetic=True)
    model.eval()
    torch.manual_seed(7)
    probe = torch.randint(0, cfg.model.vocab_size, (2, 16))
    with torch.no_grad():
        _, loss_before, _ = model(probe, labels=probe)

    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path, model, opt, step=2, cfg=cfg, manifest_sha256="m" * 64, tokenizer_sha256="t" * 64
    )
    ckpt = load_checkpoint(path)
    assert ckpt["format"] == 1
    assert ckpt["config"] == cfg.to_dict()
    assert ckpt["config_hash"] == cfg.config_hash
    assert ckpt["step"] == 2
    assert ckpt["seed"] == cfg.train.seed
    assert ckpt["manifest_sha256"] == "m" * 64
    assert ckpt["tokenizer_sha256"] == "t" * 64
    assert "rng_state" in ckpt and ckpt["optimizer_state_dict"] is not None

    reloaded = Llama(cfg)
    init_from_checkpoint(reloaded, ckpt, expected_tokenizer_sha256="t" * 64)
    reloaded.eval()
    with torch.no_grad():
        _, loss_after, _ = reloaded(probe, labels=probe)
    assert torch.equal(loss_before, loss_after)


def test_init_from_guards(make_cfg, tmp_path):
    cfg, model = _small_model(make_cfg)
    save_checkpoint(tmp_path / "c.pt", model, None, step=5, cfg=cfg, tokenizer_sha256="a" * 64)
    ckpt = load_checkpoint(tmp_path / "c.pt")

    other = Llama(make_cfg())
    try:
        init_from_checkpoint(other, ckpt, expected_tokenizer_sha256="b" * 64)
    except ValueError:
        pass
    else:
        raise AssertionError("tokenizer mismatch should raise")

    wrong = Llama(make_cfg(model={"vocab_size": 64}))
    try:
        init_from_checkpoint(wrong, ckpt)
    except ValueError:
        pass
    else:
        raise AssertionError("architecture mismatch should raise")


def test_cli_init_from_starts_at_step_zero(make_cfg, tmp_path):
    cfg, model = _small_model(make_cfg)
    save_checkpoint(tmp_path / "init.pt", model, None, step=7, cfg=cfg)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg.to_dict()))
    out_dir = tmp_path / "out"
    rc = main(
        [
            "--config",
            str(cfg_path),
            "--out_dir",
            str(out_dir),
            "--synthetic",
            "--steps",
            "2",
            "--device",
            "cpu",
            "--init-from",
            str(tmp_path / "init.pt"),
        ]
    )
    assert rc == 0
    ckpt = load_checkpoint(out_dir / "ckpt.pt")
    assert ckpt["step"] == 2  # step restarted at 0, not resumed at 7+2
    assert ckpt["config"]["train"]["iters"] == 2  # --steps override is recorded in the config
