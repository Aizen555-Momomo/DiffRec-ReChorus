# -*- coding: UTF-8 -*-
"""Aggregate seed repeatability and one-factor DiffRec ablations.

Reads results/summary.json and writes results/robustness.json.  Mean and
sample standard deviation are computed over the *test* scores of seeds
42/43/44; differences are reported as percentage points (pp), i.e. 100 times
the change in the stored 0-1 metric.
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
    out = {"seeds": {}, "ablations": {}, "units": "metrics stored in [0,1]; deltas in percentage points"}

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


if __name__ == "__main__":
    main()
