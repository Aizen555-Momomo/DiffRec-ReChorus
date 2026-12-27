# -*- coding: UTF-8 -*-
"""Aggregate seed repeatability, baseline repeats, ablations, and sensitivity.

Reads results/summary.json and writes results/robustness.json.  Mean and
sample standard deviation are computed over the *test* scores of seeds
42/43/44; differences are reported as percentage points (pp), i.e. 100 times
the change in the stored 0-1 metric.  Three-seed p-values are deliberately not
reported: three independent training seeds cannot support a meaningful
significance test.  Paired user-level tests live in
``analyze_user_significance.py`` and ``user_significance.json``.
"""

import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METRICS = ["RECALL@10", "RECALL@20", "NDCG@10", "NDCG@20"]


def mean_std(values):
    return {"mean": statistics.mean(values), "std": statistics.stdev(values), "values": values}


def main():
    rows = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    by_name = {row["name"]: row for row in rows}
    out = {
        "seeds": {},
        "baselines": {},
        "ablations": {},
        "sensitivity": {},
        "units": "metrics stored in [0,1]; deltas in percentage points",
        "seed_inference_note": "Three-seed mean and sample sd describe training variability; no test with n=3 seeds is used.",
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
                    group["mean_difference_pp_vs_diffrec"] = {
                        metric: 100.0 * (
                            statistics.mean(by_name[n]["test"][metric] for n in diff_names)
                            - statistics.mean(by_name[n]["test"][metric] for n in present)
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

    # T and T-prime are small inference/training-budget checks on MovieLens-1M,
    # seed 42.  T-prime=0/T=5 is the primary run itself.
    sens_base_name = "diffrec_ml1m_t5"
    if sens_base_name in by_name:
        sens_base = by_name[sens_base_name]
        sens_items = []
        spec = [
            ("T", 2, "diffrec_ml1m_t2"),
            ("T", 5, sens_base_name),
            ("T", 10, "diffrec_ml1m_t10"),
            ("T_prime", 0, sens_base_name),
            ("T_prime", 1, "diffrec_ml1m_t5_sampling1"),
            ("T_prime", 2, "diffrec_ml1m_t5_sampling2"),
        ]
        for factor, value, name in spec:
            if name not in by_name:
                continue
            rec = by_name[name]
            sens_items.append({
                "factor": factor, "value": value, "run": name,
                "train": bool(name in ("diffrec_ml1m_t2", "diffrec_ml1m_t10")),
                "best_epoch": rec["best_epoch"],
                "dev": rec["dev"], "test": rec["test"],
                "duration_seconds": rec["duration_seconds"],
                "delta_pp_vs_main": {
                    metric: 100.0 * (rec["test"][metric] - sens_base["test"][metric])
                    for metric in METRICS
                },
            })
        out["sensitivity"] = {"dataset": "ml1m", "main": sens_base_name, "items": sens_items}

    # Separate convergence-budget check: warm-start the epoch-200 tuned
    # LightGCN checkpoint for 100 more epochs.  It is not a fourth seed and is
    # never pooled with the primary seed-42 comparison.
    ext_name = "lightgcn_ml1m_ext100"
    if ext_name in by_name and "lightgcn_ml1m" in by_name:
        ext = by_name[ext_name]
        original = by_name["lightgcn_ml1m"]
        out["lightgcn_extension"] = {
            "dataset": "ml1m", "seed": 42,
            "original_run": "lightgcn_ml1m", "extension_run": ext_name,
            "protocol": "warm-start from the epoch-200 best checkpoint; optimizer rebuilt; 100 additional epochs",
            "original": {"dev": original["dev"], "test": original["test"],
                         "best_epoch": original["best_epoch"], "duration_seconds": original["duration_seconds"]},
            "extension": {"dev": ext["dev"], "test": ext["test"],
                          "best_epoch": ext["best_epoch"], "duration_seconds": ext["duration_seconds"]},
            "delta_pp_vs_original": {
                metric: 100.0 * (ext["test"][metric] - original["test"][metric])
                for metric in METRICS
            },
        }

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
                delta = group["mean_difference_pp_vs_diffrec"][metric]
                print(f"    {metric} Diff-minus-base={delta:+.2f}pp")
    for item in out.get("sensitivity", {}).get("items", []):
        print("sensitivity", item["factor"], item["value"], "run", item["run"],
              "test R@20", item["test"]["RECALL@20"], "N@20", item["test"]["NDCG@20"])


if __name__ == "__main__":
    main()
