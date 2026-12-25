"""Recipe G config, soup averaging and selection plumbing (PLAN §15.20)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_recipe_g_configs_grid():
    expect = {
        "recipeG-rm-g1.yaml": (0.25, 3, 1875),
        "recipeG-rm-g2.yaml": (0.25, 4, 2500),
        "recipeG-rm-g3.yaml": (0.30, 3, 1875),
    }
    for name, (lam, ep, it) in expect.items():
        raw = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
        r = raw["reward"]
        assert r["unfreeze_last_n"] == 8 and r["freeze_backbone"] is True
        assert r["anchor_weight"] == lam
        assert r["epochs"] == ep and raw["train"]["iters"] == it
        assert isinstance(raw["train"]["lr"], float) and raw["train"]["lr"] == 1.5e-5
        assert r["dev_ratio_limit"] == 1.03


def test_average_state_dicts():
    soup = _load("soup_recipeG", ROOT / "scripts" / "soup_recipeG.py")
    a = {"w": torch.tensor([1.0, 2.0]), "n": torch.tensor(3)}
    b = {"w": torch.tensor([3.0, 4.0]), "n": torch.tensor(5)}
    out = soup.average_state_dicts([(a, 0.25), (b, 0.75)])
    assert torch.allclose(out["w"], torch.tensor([2.5, 3.5]))
    assert int(out["n"]) == 3  # non-floating entries copied from first


def test_select_recipe_g(tmp_path):
    mod = _load("select_recipeG", ROOT / "scripts" / "select_recipeG.py")

    def write(tag, acc, ratio, eligible=True):
        d = tmp_path / f"2026-12-25-recipeG-rm-{tag}"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(
            json.dumps(
                {
                    "dev": {
                        "accuracy": acc,
                        "families": {
                            "shuffle_sentences": {"accuracy": 0.99},
                            "swap_last_two": {"accuracy": 0.9},
                            "truncated": {"accuracy": 0.99},
                            "wrong_story": {"accuracy": 0.9},
                        },
                    },
                    "dev_sft_loss": 0.92,
                    "dev_sft_loss_ratio": ratio,
                    "unfreeze_last_n": 8,
                    "anchor_weight": 0.0,
                    "eligible": eligible,
                    "train_wall_s": 0.0,
                }
            ),
            encoding="utf-8",
        )

    write("s1", 0.969, 1.01)
    write("s2", 0.971, 1.01)
    write("s3", 0.970, 1.01)
    write("s4", 0.968, 1.01)
    write("g1", 0.970, 1.01)
    write("g2", 0.971, 1.008)
    write("g3", 0.99, 1.02, eligible=False)
    out = mod.select(tmp_path)
    assert out["selected"] == "g2"  # tie on 0.971 -> lower ratio
    assert out["g3"]["eligible"] is False
