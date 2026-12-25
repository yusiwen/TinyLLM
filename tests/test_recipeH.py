"""Recipe H soup/selection plumbing (PLAN §15.21)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_recipe_h_weights_sum_to_one():
    mod = _load("soup_recipeH", ROOT / "scripts" / "soup_recipeH.py")
    assert len(mod.SOUPS) == 6
    for mix in mod.SOUPS.values():
        assert abs(sum(w for _, w in mix) - 1.0) < 1e-9


def test_select_recipe_h(tmp_path):
    mod = _load("select_recipeH", ROOT / "scripts" / "select_recipeH.py")

    def write(tag, acc, ratio, eligible=True):
        d = tmp_path / f"2026-12-25-recipeH-rm-{tag}"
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

    for tag, acc, ratio in [
        ("h1", 0.969, 1.01),
        ("h2", 0.970, 1.015),
        ("h3", 0.970, 1.02),
        ("h4", 0.968, 1.03),
        ("h5", 0.967, 1.01),
        ("h6", 0.966, 1.01),
    ]:
        write(tag, acc, ratio)
    out = mod.select(tmp_path)
    assert out["selected"] == "h2"
