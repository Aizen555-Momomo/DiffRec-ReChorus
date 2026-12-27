# -*- coding: UTF-8 -*-
"""Paired user-level tests for the three-seed baseline comparisons.

Inputs are the per-user test outcomes exported by export_per_user_metrics.py:
Recall@20 is a binary hit (one held-out target per user) and is tested with
an exact two-sided McNemar test (binomial test on the discordant pairs);
NDCG@20 is a paired continuous score and is tested with a two-sided Wilcoxon
signed-rank test.  Seed 42 is the pre-specified primary run for inferential
statements.  Seeds 43 and 44 are reported as replication evidence, not pooled
as if they were independent users.  Holm adjustment covers the six primary
tests (three dataset/baseline comparisons times two metrics).

    python scripts/analyze_user_significance.py
Writes results/user_significance.json.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, rankdata, t as t_dist, wilcoxon


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PER_USER = RESULTS / "per_user"
METRICS = ("RECALL@20", "NDCG@20")


def ci95(diff):
    n = len(diff)
    se = float(np.std(diff, ddof=1) / np.sqrt(n))
    crit = float(t_dist.ppf(0.975, n - 1))
    mean = float(np.mean(diff))
    return [100.0 * (mean - crit * se), 100.0 * (mean + crit * se)]


def recall_test(hit_diff, hit_base):
    a = np.asarray(hit_diff, dtype=np.int64)
    b = np.asarray(hit_base, dtype=np.int64)
    assert set(np.unique(a)).issubset({0, 1}) and set(np.unique(b)).issubset({0, 1})
    diff_only = int(np.sum((a == 1) & (b == 0)))   # DiffRec hit, baseline miss
    base_only = int(np.sum((a == 0) & (b == 1)))   # baseline hit, DiffRec miss
    discordant = diff_only + base_only
    p_value = 1.0 if discordant == 0 else float(
        binomtest(diff_only, discordant, 0.5, alternative="two-sided").pvalue)
    diff = a - b
    return {
        "method": "exact McNemar (two-sided binomial test on discordant pairs)",
        "n_users": int(len(a)),
        "diffrec_hits": int(a.sum()),
        "baseline_hits": int(b.sum()),
        "diffrec_only_hits": diff_only,
        "baseline_only_hits": base_only,
        "both_hit": int(np.sum((a == 1) & (b == 1))),
        "neither_hit": int(np.sum((a == 0) & (b == 0))),
        "mean_difference": float(diff.mean()),
        "mean_difference_pp": float(100.0 * diff.mean()),
        "ci95_pp": ci95(diff.astype(float)),
        "p_two_sided": p_value,
    }


def ndcg_test(score_diff, score_base):
    a = np.asarray(score_diff, dtype=np.float64)
    b = np.asarray(score_base, dtype=np.float64)
    diff = a - b
    nonzero = diff != 0.0
    n_nonzero = int(nonzero.sum())
    if n_nonzero == 0:
        statistic, p_value, rank_biserial = 0.0, 1.0, 0.0
    else:
        test = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox", method="approx",
                        correction=False)
        statistic = float(test.statistic)
        p_value = float(test.pvalue)
        ranks = rankdata(np.abs(diff[nonzero]), method="average")
        pos = float(ranks[diff[nonzero] > 0].sum())
        neg = float(ranks[diff[nonzero] < 0].sum())
        rank_biserial = (pos - neg) / (pos + neg)
    return {
        "method": "two-sided Wilcoxon signed-rank (normal approximation, zero differences dropped)",
        "n_users": int(len(a)),
        "nonzero_differences": n_nonzero,
        "positive_users": int(np.sum(diff > 0)),
        "negative_users": int(np.sum(diff < 0)),
        "tied_users": int(np.sum(diff == 0)),
        "mean_difference": float(diff.mean()),
        "mean_difference_pp": float(100.0 * diff.mean()),
        "median_difference_pp": float(100.0 * np.median(diff)),
        "ci95_pp": ci95(diff),
        "wilcoxon_statistic": statistic,
        "rank_biserial": float(rank_biserial),
        "p_two_sided": p_value,
    }


def holm_adjust(p_values):
    """Holm step-down adjusted p-values (same order returned)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[idx]))
        adjusted[idx] = running
    return adjusted


def main():
    datasets = {
        "ml1m": ("diffrec_ml1m_t5", {"bprmf": "bprmf_ml1m"}),
        # MovieLens-1M LightGCN remains a single seed; only complete groups enter inference.
        "grocery": ("diffrec_grocery_t5", {"bprmf": "bprmf_grocery", "lightgcn": "lightgcn_grocery"}),
    }
    seeds = (42, 43, 44)
    out = {
        "design": {
            "unit": "test user (paired across models for the same dataset and seed)",
            "recall_metric": "binary hit@20 (one held-out target per user)",
            "ndcg_metric": "NDCG@20 continuous per user",
            "recall_test": "exact two-sided McNemar",
            "ndcg_test": "two-sided Wilcoxon signed-rank",
            "primary_seed": 42,
            "replication_seeds": [43, 44],
            "multiplicity": "Holm adjustment across the six pre-specified primary-seed tests; replication seeds are descriptive",
            "seed_inference": "Three seeds are not treated as 30,000 independent observations; seed-level mean and sd remain the training-variability summary.",
        },
        "comparisons": {},
    }
    primary = []
    for dataset, (diff_base, models) in datasets.items():
        out["comparisons"][dataset] = {}
        for model, base_name in models.items():
            comp = {"model": model, "seeds": {}}
            for seed in seeds:
                suffix = "" if seed == 42 else f"_seed{seed}"
                diff_name = diff_base + suffix
                base_run = base_name + suffix
                with np.load(PER_USER / (diff_name + ".npz")) as a, \
                     np.load(PER_USER / (base_run + ".npz")) as b:
                    if not np.array_equal(a["user_ids"], b["user_ids"]):
                        raise AssertionError("user alignment differs: %s vs %s" % (diff_name, base_run))
                    rt = recall_test(a["hit20"], b["hit20"])
                    nt = ndcg_test(a["ndcg20"], b["ndcg20"])
                comp["seeds"][str(seed)] = {
                    "diffrec_run": diff_name,
                    "baseline_run": base_run,
                    "RECALL@20": rt,
                    "NDCG@20": nt,
                }
                if seed == 42:
                    primary.append((dataset, model, "RECALL@20", rt))
                    primary.append((dataset, model, "NDCG@20", nt))
            out["comparisons"][dataset][model] = comp
    adjusted = holm_adjust([item[3]["p_two_sided"] for item in primary])
    for (dataset, model, metric, test), p_adj in zip(primary, adjusted):
        test["p_holm_six_primary"] = float(p_adj)
    out["primary_tests"] = [
        {"dataset": dataset, "model": model, "metric": metric,
         "p_raw": item["p_two_sided"], "p_holm_six_primary": item["p_holm_six_primary"]}
        for dataset, model, metric, item in primary
    ]
    (RESULTS / "user_significance.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for dataset, models in out["comparisons"].items():
        for model, comp in models.items():
            print(f"[{dataset} / {model}] (seed 42 primary)")
            for metric in METRICS:
                test = comp["seeds"]["42"][metric]
                print(f"  {metric}: mean_diff={test['mean_difference_pp']:+.2f}pp p={test['p_two_sided']:.4g} "
                      f"Holm={test.get('p_holm_six_primary', float('nan')):.4g}")
            for seed in (43, 44):
                r = comp["seeds"][str(seed)]["RECALL@20"]
                n = comp["seeds"][str(seed)]["NDCG@20"]
                print(f"    seed{seed}: R diff={r['mean_difference_pp']:+.2f}pp p={r['p_two_sided']:.4g}; "
                      f"N diff={n['mean_difference_pp']:+.2f}pp p={n['p_two_sided']:.4g}")


if __name__ == "__main__":
    main()
