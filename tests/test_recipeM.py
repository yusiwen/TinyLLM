"""Recipe M tests: reward mix helper, quality bar helper, config pre-registration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from tinyllm.ppo import _combine_terminal_rewards, _evaluate_quality_bar


def test_combine_terminal_rewards_sources():
    rm = np.array([10.0, -2.5])
    ver = np.array([1.0, 0.0])
    assert np.allclose(_combine_terminal_rewards("rm", rm, ver), rm)
    assert np.allclose(_combine_terminal_rewards("verifier", rm, ver), ver)
    assert np.allclose(
        _combine_terminal_rewards("mix", rm, ver, rm_weight=1.0, verifier_weight=5.0),
        np.array([15.0, -2.5]),
    )


def _fams(a: float, b: float, c: float, d: float) -> dict:
    names = ("subject", "two_subjects", "target_word", "three_sentences")
    return {n: {"pass_rate": v} for n, v in zip(names, (a, b, c, d))}


def test_quality_bar_met_and_missed():
    base_f = _fams(0.685, 0.305, 0.205, 0.0)
    # overall +0.05, no family below -0.05, two families improve by >= +0.05
    ok = _evaluate_quality_bar(
        0.3500, _fams(0.80, 0.26, 0.26, 0.0), 0.2988, base_f,
        overall_delta_min=0.05, max_family_drop=0.05,
        min_families_improved=2, family_improve_min=0.05,
    )
    assert ok["available"] and ok["quality_bar_met"]
    assert ok["families_improved"] == 2 and ok["worst_family_delta"] >= -0.05

    bad = _evaluate_quality_bar(
        0.3488, _fams(0.90, 0.10, 0.20, 0.0), 0.2988, base_f,
        overall_delta_min=0.05, max_family_drop=0.05,
        min_families_improved=2, family_improve_min=0.05,
    )
    assert bad["available"] and not bad["quality_bar_met"]
    assert bad["worst_family_delta"] < -0.05

    unavail = _evaluate_quality_bar(None, {}, 0.2988, base_f,
                                    overall_delta_min=0.05, max_family_drop=0.05,
                                    min_families_improved=2, family_improve_min=0.05)
    assert not unavail["available"] and not unavail["quality_bar_met"]


def test_recipe_m_config_matches_pre_registration():
    raw = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / "recipeM-ppo.yaml").read_text(
            encoding="utf-8"
        )
    )
    p = raw["ppo"]
    assert raw["name"] == "recipeM-ppo"
    assert raw["train"]["iters"] == 300 and raw["train"]["lr"] == 3.0e-6
    assert p["reward_source"] == "mix"
    assert p["reward_rm_weight"] == 1.0 and p["reward_verifier_weight"] == 5.0
    assert p["reward_scale"] == 0.1 and p["reward_clip"] == 5.0
    assert p["prompts_per_step"] == 32 and p["ppo_epochs"] == 2
    assert p["kl_coef"] == 0.15 and p["guard_interval"] == 10
    assert p["kl_mean_guard"] == 0.5 and p["normalize_advantages"] is True
    q = p["quality_bar"]
    assert q == {
        "overall_delta_min": 0.05,
        "max_family_drop": 0.05,
        "min_families_improved": 2,
        "family_improve_min": 0.05,
    }
