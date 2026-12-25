"""Recipe F config and selection plumbing (PLAN §15.19)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_recipe_f_configs_grid():
    expect = {
        "recipeF-rm-f1.yaml": (0.10, 1e-5),
        "recipeF-rm-f2.yaml": (0.15, 1e-5),
        "recipeF-rm-f3.yaml": (0.10, 1.5e-5),
        "recipeF-rm-f4.yaml": (0.20, 1.5e-5),
    }
    for name, (lam, lr) in expect.items():
        raw = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
        r = raw["reward"]
        assert r["unfreeze_last_n"] == 8 and r["freeze_backbone"] is True
        assert r["anchor_weight"] == lam
        assert r["epochs"] == 3 and raw["train"]["iters"] == 1875
        assert isinstance(raw["train"]["lr"], float) and raw["train"]["lr"] == lr
        assert r["anchor_file"] == "data/processed/sft_train_100k.jsonl"
        assert r["dev_ratio_limit"] == 1.03


def test_select_recipe_f(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "select_recipeF", ROOT / "scripts" / "select_recipeF.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    def write(tag, acc, ratio, eligible):
        d = tmp_path / f"2026-12-25-recipeF-rm-{tag}"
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
                    "anchor_weight": 0.5,
                    "eligible": eligible,
                    "train_wall_s": 1.0,
                }
            ),
            encoding="utf-8",
        )

    write("f1", 0.955, 1.02, True)
    write("f2", 0.97, 1.02, True)
    write("f3", 0.97, 1.01, True)
    write("f4", 0.99, 1.05, False)
    out = mod.select(tmp_path)
    assert out["selected"] == "f3"  # tie on accuracy -> lower ratio
    assert out["f4"]["eligible"] is False
