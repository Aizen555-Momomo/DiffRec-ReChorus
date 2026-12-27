# -*- coding: UTF-8 -*-
"""Re-load selected trained checkpoints and save per-user test predictions.

The main report previously used paired t-tests over three seeds, which are not
defensible significance tests.  This script exports, for every core run in the
three-seed comparison, one row per test user with the binary Hit@20 outcome
(Recall@20 with one target per user) and the continuous NDCG@20 value.  The
actual paired user-level tests are implemented in analyze_user_significance.py.

Usage (project root):
    python scripts/export_per_user_metrics.py
    python scripts/export_per_user_metrics.py --names diffrec_ml1m_t5,bprmf_ml1m
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
RESULTS = ROOT / "results"
DEFAULT_NAMES = [
    "diffrec_ml1m_t5", "diffrec_ml1m_t5_seed43", "diffrec_ml1m_t5_seed44",
    "diffrec_grocery_t5", "diffrec_grocery_t5_seed43", "diffrec_grocery_t5_seed44",
    "bprmf_ml1m", "bprmf_ml1m_seed43", "bprmf_ml1m_seed44",
    "bprmf_grocery", "bprmf_grocery_seed43", "bprmf_grocery_seed44",
    "lightgcn_grocery", "lightgcn_grocery_seed43", "lightgcn_grocery_seed44",
    "lightgcn_ml1m",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", default="", help="Comma-separated run names (default: core comparison runs).")
    parser.add_argument("--force", action="store_true")
    opt = parser.parse_args()
    names = [x for x in opt.names.split(",") if x] or list(DEFAULT_NAMES)
    configs = json.loads((RESULTS / "configs.json").read_text(encoding="utf-8"))
    by_name = {cfg["name"]: cfg for cfg in configs}
    summary = {row["name"]: row for row in json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))}
    out_dir = RESULTS / "per_user"
    log_dir = RESULTS / "logs" / "per_user"
    console_dir = RESULTS / "console" / "per_user"
    for d in (out_dir, log_dir, console_dir):
        d.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    skipped = []
    for name in names:
        out_path = out_dir / (name + ".npz")
        if out_path.exists() and not opt.force:
            print("exists, skip:", name)
            skipped.append(name)
            continue
        if name not in by_name or name not in summary:
            print("MISSING config/summary, skip:", name)
            continue
        cfg = by_name[name]
        model_path = RESULTS / "checkpoints" / (name + ".pt")
        if not model_path.exists():
            print("MISSING checkpoint, skip:", name)
            continue
        args = list(cfg["args"])
        # Remove run-control flags and build an evaluation-only invocation that
        # reuses the exact checkpoint produced by the formal run.
        cleanup = {"--train", "--load", "--regenerate", "--save_final_results", "--per_user_output"}
        cleaned = []
        i = 0
        while i < len(args):
            if args[i] in cleanup:
                i += 2
            else:
                cleaned.append(args[i])
                i += 1
        cmd = [sys.executable, "main.py"] + cleaned + [
            "--train", "0", "--load", "1", "--regenerate", "0",
            "--path", "../data/", "--num_workers", "0", "--verbose", "10",
            "--log_file", "../results/logs/per_user/" + name + ".log",
            "--model_path", "../results/checkpoints/" + name + ".pt",
            "--per_user_output", "../results/per_user/" + name + ".npz",
            "--save_final_results", "0",
        ]
        console_path = console_dir / (name + ".txt")
        print("Scoring", name, flush=True)
        with console_path.open("w", encoding="utf-8") as out:
            proc = subprocess.run(cmd, cwd=str(SRC), env=env, stdout=out, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print("FAILED:", name, "see", console_path)
            raise SystemExit(proc.returncode)
        with np.load(out_path) as arr:
            r = float(arr["hit20"].mean())
            n = float(arr["ndcg20"].mean())
            n_users = len(arr["hit20"])
        expected_r = summary[name]["test"]["RECALL@20"]
        expected_n = summary[name]["test"]["NDCG@20"]
        # Logs store four decimals; allow that rounding, not a larger mismatch.
        if abs(r - expected_r) > 1e-4 or abs(n - expected_n) > 1e-4:
            raise AssertionError((name, r, expected_r, n, expected_n))
        print(f"  users={n_users} R@20={100*r:.4f}% N@20={100*n:.4f}% (matches formal log)")
    print("Per-user export complete; skipped existing:", len(skipped))


if __name__ == "__main__":
    main()
