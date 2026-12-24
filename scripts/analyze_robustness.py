# -*- coding: UTF-8 -*-
"""Aggregate seed repeatability, baseline repeats, and one-factor DiffRec ablations.

Reads results/summary.json and writes results/robustness.json.  Mean and
sample standard deviation are computed over the *test* scores of seeds
42/43/44; differences are reported as percentage points (pp), i.e. 100 times
the change in the stored 0-1 metric.  Complete three-seed baseline groups
also include nominal two-sided paired t-tests against DiffRec at the same
seeds.  With n=3 these tests are exploratory and have very low power.
"""

import json
import math
import statistics
from pathlib import Path

try:
    from scipy.stats import ttest_rel
except ImportError:  # aggregator still works if only standard library is present
    ttest_rel = None


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METRICS = ["RECALL@10", "RECALL@20", "NDCG@10", "NDCG@20"]


def mean_std(values):
    return {"mean": statistics.mean(values), "std": statistics.stdev(values), "values": values}


def paired_test(diff_values, base_values):
    """Return a nominal paired-t result, including the three differences."""
    differences = [a - b for a, b in zip(diff_values, base_values)]
    mean = statistics.mean(differences)
    sd = statistics.stdev(differences)
    result = {
        "n": len(differences),
        "differences": differences,
        "mean_difference": mean,
        "mean_difference_pp": 100.0 * mean,
        "sd_difference_pp": 100.0 * sd,
    }
    if ttest_rel is None:
        result.update({"method": "paired t-test unavailable (SciPy missing)", "t": None, "p_two_sided": None})
    elif sd == 0.0:
        result.update({
            "method": "two-sided paired t-test",
            "t": None if mean == 0.0 else math.copysign(math.inf, mean),
            "p_two_sided": 1.0 if mean == 0.0 else 0.0,
        })
    else:
        test = ttest_rel(diff_values, base_values)
        result.update({"method": "two-sided paired t-test", "t": float(test.statistic), "p_two_sided": float(test.pvalue)})
    return result


def main():
    rows = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    by_name = {row["name"]: row for row in rows}
    out = {
        "seeds": {},
        "baselines": {},
        "ablations": {},
        "units": "metrics stored in [0,1]; deltas in percentage points",
        "paired_test_note": "Nominal two-sided paired t-tests, n=3 seeds, df=2, not multiplicity-adjusted; exploratory only.",
    }

    for dataset in ("ml1m", "grocery"):
        names = [f"diffrec_{dataset}_t5"] + [
            f"diffrec_{dataset}_t5_seed{seed}" for seed in (43, 44)
        ]
        present = [name for name in names if name in by_name]
        if len(present) != 3:
            out["seeds"][dataset] = {"complete": False, "present": present}
            continue
        metrics = {
            metric: mean_std([by_name[name]["test"][metric] for name in present])
            for metric in METRICS
        }
        out["seeds"][dataset] = {
            "complete": True,
            "runs": present,
            "metrics": metrics,
            "duration_seconds": [by_name[name]["duration_seconds"] for name in present],
        }

    # Same-budget seed repeats for the affordable strong baselines.  BPR-MF is
    # repeated on both datasets; LightGCN on Grocery is cheap enough to repeat,
    # while the tuned MovieLens-1M LightGCN remains a single 2.6-hour run.
    baseline_specs = {
        "ml1m": (("bprmf", "bprmf_ml1m"), ("lightgcn", "lightgcn_ml1m")),
        "grocery": (("bprmf", "bprmf_grocery"), ("lightgcn", "lightgcn_grocery")),
    }
    for dataset, specs in baseline_specs.items():
        groups = {}
        diff_names = [f"diffrec_{dataset}_t5"] + [
            f"diffrec_{dataset}_t5_seed{seed}" for seed in (43, 44)
        ]
        for model, base_name in specs:
            names = [base_name] + [f"{base_name}_seed{seed}" for seed in (43, 44)]
            present = [name for name in names if name in by_name]
            group = {"complete": len(present) == 3, "present": present, "seed42_run": base_name}
            if group["complete"]:
                group["metrics"] = {
                    metric: mean_std([by_name[name]["test"][metric] for name in present])
                    for metric in METRICS
                }
                group["duration_seconds"] = [by_name[name]["duration_seconds"] for name in present]
                if all(name in by_name for name in diff_names):
                    group["paired_vs_diffrec"] = {
                        metric: paired_test(
                            [by_name[name]["test"][metric] for name in diff_names],
                            [by_name[name]["test"][metric] for name in present],
                        )
                        for metric in METRICS
                    }
            groups[model] = group
        out["baselines"][dataset] = groups

    for dataset in ("ml1m", "grocery"):
        main_name = f"diffrec_{dataset}_t5"
        base = by_name[main_name]
        variants = [
            ("reweight=0", f"diffrec_{dataset}_t5_unweighted", "reweight", 0),
        ]
        if dataset == "ml1m":
            variants += [
                ("noise_scale=0.001", "diffrec_ml1m_t5_noise0p001", "noise_scale", 0.001),
                ("noise_scale=0.1", "diffrec_ml1m_t5_noise0p1", "noise_scale", 0.1),
            ]
        else:
            variants += [
                ("noise_scale=0.001", "diffrec_grocery_t5_noise0p001", "noise_scale", 0.001),
                ("noise_scale=0.01", "diffrec_grocery_t5_noise0p01", "noise_scale", 0.01),
            ]
        items = []
        for label, name, factor, value in variants:
            if name not in by_name:
                items.append({"label": label, "run": name, "complete": False})
                continue
            rec = by_name[name]
            item = {
                "label": label,
                "run": name,
                "factor": factor,
                "value": value,
                "best_epoch": rec["best_epoch"],
                "duration_seconds": rec["duration_seconds"],
                "test": rec["test"],
                "delta_pp_vs_main": {
                    metric: 100.0 * (rec["test"][metric] - base["test"][metric])
                    for metric in METRICS
                },
            }
            items.append(item)
        out["ablations"][dataset] = {"main": main_name, "variants": items}

    (RESULTS / "robustness.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for dataset, group in out["seeds"].items():
        if not group["complete"]:
            print("seeds", dataset, "INCOMPLETE")
            continue
        print(f"[{dataset}] seeds 42/43/44")
        for metric, stats in group["metrics"].items():
            print(f"  {metric}: mean={100 * stats['mean']:.2f}% std={100 * stats['std']:.2f} pp")
    for dataset, group in out["ablations"].items():
        print(f"[{dataset}] ablations vs main")
        for item in group["variants"]:
            if not item.get("complete", True):
                print(" ", item["label"], "INCOMPLETE")
                continue
            delta = item["delta_pp_vs_main"]
            print(
                f"  {item['label']}: best={item['best_epoch']} "
                f"R@20={100 * item['test']['RECALL@20']:.2f}% "
                f"N@20={100 * item['test']['NDCG@20']:.2f}% "
                f"dR20={delta['RECALL@20']:+.2f}pp dN20={delta['NDCG@20']:+.2f}pp"
            )
    for dataset, groups in out["baselines"].items():
        print(f"[{dataset}] baseline seed repeats")
        for model, group in groups.items():
            if not group["complete"]:
                print(f"  {model}: incomplete/single ({len(group['present'])} present)")
                continue
            r = group["metrics"]["RECALL@20"]
            n = group["metrics"]["NDCG@20"]
            print(
                f"  {model}: R@20={100*r['mean']:.2f}%±{100*r['std']:.2f}pp "
                f"N@20={100*n['mean']:.2f}%±{100*n['std']:.2f}pp"
            )
            for metric in ("RECALL@20", "NDCG@20"):
                pt = group["paired_vs_diffrec"][metric]
                print(
                    f"    {metric} Diff-minus-base={pt['mean_difference_pp']:+.2f}pp "
                    f"t={pt['t']} p={pt['p_two_sided']}"
                )


if __name__ == "__main__":
    main()
