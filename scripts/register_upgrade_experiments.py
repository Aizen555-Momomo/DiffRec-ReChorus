# -*- coding: UTF-8 -*-
"""Register the reviewer-requested robustness and ablation runs.

The entries are derived from the two main DiffRec configurations so that only
one factor changes per run.  The script is idempotent and only appends entries
whose names are not already present in results/configs.json.

    python scripts/register_upgrade_experiments.py
"""

import copy
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "results" / "configs.json"


def replace_arg(args, flag, value):
    result = list(args)
    where = result.index(flag)
    result[where + 1] = str(value)
    return result


def main():
    configs = json.loads(CONFIGS.read_text(encoding="utf-8"))
    by_name = {cfg["name"]: cfg for cfg in configs}
    new = []

    # Three-seed estimate: seed 42 is already the main run; add 43 and 44.
    for dataset, base in (
        ("ml1m", "diffrec_ml1m_t5"),
        ("grocery", "diffrec_grocery_t5"),
    ):
        for seed in (43, 44):
            name = f"diffrec_{dataset}_t5_seed{seed}"
            if name not in by_name:
                cfg = copy.deepcopy(by_name[base])
                cfg["name"] = name
                cfg["suite"] = "ablations"
                cfg["args"] = replace_arg(cfg["args"], "--random_seed", seed)
                new.append(cfg)

    # Repeat the affordable strong discriminative baselines under the same
    # three seeds.  BPR-MF is affordable on both datasets; for Grocery the
    # lightweight LightGCN runs are also repeated.  The tuned ML-1M LightGCN
    # takes about 2.6 hours per seed, so it remains a documented single run.
    for base in (
        "bprmf_ml1m",
        "bprmf_grocery",
        "lightgcn_grocery",
    ):
        for seed in (43, 44):
            name = f"{base}_seed{seed}"
            if name not in by_name:
                cfg = copy.deepcopy(by_name[base])
                cfg["name"] = name
                cfg["suite"] = "ablations"
                cfg["args"] = replace_arg(cfg["args"], "--random_seed", seed)
                new.append(cfg)

    # Direct ablation of the SNR-derived timestep loss weighting.
    for dataset, base in (
        ("ml1m", "diffrec_ml1m_t5"),
        ("grocery", "diffrec_grocery_t5"),
    ):
        name = f"diffrec_{dataset}_t5_unweighted"
        if name not in by_name:
            cfg = copy.deepcopy(by_name[base])
            cfg["name"] = name
            cfg["suite"] = "ablations"
            cfg["args"] = replace_arg(cfg["args"], "--reweight", 0)
            new.append(cfg)

    # One-at-a-time noise-scale sensitivity around the selected scale.
    for dataset, base, scales in (
        ("ml1m", "diffrec_ml1m_t5", (("0.001", "0p001"), ("0.1", "0p1"))),
        ("grocery", "diffrec_grocery_t5", (("0.001", "0p001"), ("0.01", "0p01"))),
    ):
        for scale, tag in scales:
            name = f"diffrec_{dataset}_t5_noise{tag}"
            if name not in by_name:
                cfg = copy.deepcopy(by_name[base])
                cfg["name"] = name
                cfg["suite"] = "ablations"
                cfg["args"] = replace_arg(cfg["args"], "--noise_scale", scale)
                new.append(cfg)

    if new:
        configs.extend(new)
        CONFIGS.write_text(json.dumps(configs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for cfg in new:
        print("registered", cfg["name"])
    if not new:
        print("All upgrade experiments were already registered.")


if __name__ == "__main__":
    main()
