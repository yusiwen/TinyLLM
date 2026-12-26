"""Recipe J configs and selection plumbing (PLAN §15.23)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_recipe_j_configs():
    for name, head, pool in [
        ("recipeJ-rm-j1.yaml", "linear", "last"),
        ("recipeJ-rm-j2.yaml", "linear", "last_mean_prompt"),
    ]:
        raw = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
        r = raw["reward"]
        assert raw["train"]["batch_size"] == 32
        assert raw["train"]["iters"] == 4686 and r["epochs"] == 3
        assert r["train_file"] == "data/processed/pref_train_50k.jsonl"
        assert r["dev_file"] == "data/processed/pref_dev_50k.jsonl"
        assert r["heldout_file"] == "data/processed/pref_heldout.jsonl"
        assert r["dev_accuracy_min"] == 0.970
        assert r["dev_ratio_limit"] == 1.03
        assert r.get("head_type", "linear") == head and r.get("pool", "last") == pool
        assert isinstance(raw["train"]["lr"], float)
        if name.endswith("j2.yaml"):
            assert isinstance(r["head_lr"], float) and r["head_lr"] == 5e-4


def test_manifest_pref_50k_present_and_old_refs():
    m = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    old = m["pref"]
    new = m["pref_50k"]
    assert old["train"]["pairs"] == 20000 and old["dev"]["pairs"] == 1000
    assert new["train"]["pairs"] == 50000 and new["dev"]["pairs"] == 1000
    assert new["train"]["families"] == {
        "shuffle_sentences": 20000,
        "swap_last_two": 15000,
        "wrong_story": 10000,
        "truncated": 5000,
    }
    assert new["heldout"]["sha256"] == old["heldout"]["sha256"]


def test_select_recipe_j(tmp_path):
    mod = importlib.util.spec_from_file_location(
        "select_recipeJ", ROOT / "scripts" / "select_recipeJ.py"
    )
    spec_mod = importlib.util.module_from_spec(mod)
    assert mod.loader is not None
    mod.loader.exec_module(spec_mod)

    def write(tag, acc, ratio, eligible=True):
        d = tmp_path / f"2026-12-25-recipeJ-rm-{tag}"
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
                    "anchor_weight": 0.25,
                    "eligible": eligible,
                    "train_wall_s": 1.0,
                }
            ),
            encoding="utf-8",
        )

    write("j1", 0.972, 1.01)
    write("j2", 0.973, 1.02)
    out = spec_mod.select(tmp_path)
    assert out["selected"] == "j2"
