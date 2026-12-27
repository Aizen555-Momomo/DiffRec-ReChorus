# -*- coding: UTF-8 -*-
"""Register the reviewer-requested T and T-prime sensitivity checks.

T' (``sampling_steps``) only changes deterministic reverse inference, so the
trained seed-42 checkpoint is reused (``--train 0 --load 1``).  T changes the
diffusion forward process, so T=2 and T=10 are trained from scratch with the
same seed, network and training budget as the T=5 primary run.

    python scripts/register_sensitivity_experiments.py
"""

import copy
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "results" / "configs.json"


def replace_arg(args, flag, value):
    result = list(args)
    if flag not in result:
        raise KeyError(flag)
    result[result.index(flag) + 1] = str(value)
    return result


def main():
    configs = json.loads(CONFIGS.read_text(encoding="utf-8"))
    by_name = {cfg["name"]: cfg for cfg in configs}
    new = []

    base = by_name["diffrec_ml1m_t5"]
    for steps in (2, 10):
        name = f"diffrec_ml1m_t{steps}"
        if name not in by_name:
            cfg = copy.deepcopy(base)
            cfg["name"] = name
            cfg["suite"] = "sensitivity"
            cfg["args"] = replace_arg(cfg["args"], "--steps", steps)
            new.append(cfg)

    for sampling_steps in (1, 2):
        name = f"diffrec_ml1m_t5_sampling{sampling_steps}"
        if name not in by_name:
            cfg = copy.deepcopy(base)
            cfg["name"] = name
            cfg["suite"] = "sensitivity"
            cfg["checkpoint_from"] = "diffrec_ml1m_t5"
            cfg["args"] = replace_arg(cfg["args"], "--sampling_steps", sampling_steps)
            cfg["args"] = replace_arg(cfg["args"], "--train", 0)
            cfg["args"] += ["--load", "1"]
            new.append(cfg)

    # MovieLens-1M tuned LightGCN reached its epoch-200 limit with the best
    # validation epoch at 199.  Warm-start from that selected checkpoint for
    # 100 additional epochs to check whether the ranking gap is a budget
    # artifact.  The optimizer is rebuilt, so this is a continuation check,
    # not a claim of one uninterrupted 300-epoch optimization trajectory.
    name = "lightgcn_ml1m_ext100"
    if name not in by_name:
        cfg = copy.deepcopy(by_name["lightgcn_ml1m"])
        cfg["name"] = name
        cfg["suite"] = "sensitivity"
        cfg["checkpoint_from"] = "lightgcn_ml1m"
        cfg["args"] = replace_arg(cfg["args"], "--epoch", 100)
        cfg["args"] += ["--load", "1"]
        new.append(cfg)

    if new:
        configs.extend(new)
        CONFIGS.write_text(json.dumps(configs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for cfg in new:
        print("registered", cfg["name"])
    if not new:
        print("All sensitivity experiments were already registered.")


if __name__ == "__main__":
    main()
