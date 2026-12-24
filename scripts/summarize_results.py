# -*- coding: UTF-8 -*-
"""Collect final dev/test metrics, curves and wall-clock time from ReChorus logs.

Run after experiments: python scripts/summarize_results.py
Outputs: results/summary.json, results/results.csv, results/curves.json
"""

import csv
import json
import re
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results"
LOGS = RESULT_DIR / "logs"
METRIC_KEYS = ["RECALL@10", "RECALL@20", "NDCG@10", "NDCG@20"]


def parse_metrics(text):
    out = {}
    for key, value in re.findall(r"([A-Za-z]+@\d+):([0-9.eE+-]+)", text):
        out[key.upper()] = float(value)
    return out


def duration_seconds(text):
    match = re.search(
        r"BEGIN:\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*?"
        r"END:\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", text, re.S)
    if not match:
        return None
    start, end = (datetime.strptime(value, "%Y-%m-%d %H:%M:%S") for value in match.groups())
    return (end - start).total_seconds()


def main():
    configs = json.loads((RESULT_DIR / "configs.json").read_text(encoding="utf-8"))
    summary = []
    curves = {}
    for cfg in configs:
        name = cfg["name"]
        path = LOGS / (name + ".log")
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        # ReChorus appends to an existing log.  Only the last BEGIN...END
        # invocation is the formal run; falling back to an earlier complete
        # block would silently report stale hyperparameters after a crash.
        starts = list(re.finditer(
            r"BEGIN:\s*\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", text))
        if starts:
            text = text[starts[-1].start():]
        args = cfg["args"]
        dataset = args[args.index("--dataset") + 1] if "--dataset" in args else ""
        model = args[args.index("--model_name") + 1] if "--model_name" in args else ""
        dev_tail = re.findall(r"Dev\s+After Training:\s*\((.*?)\)", text, re.S)
        test_tail = re.findall(r"Test After Training:\s*\((.*?)\)", text, re.S)
        if not (dev_tail and test_tail):
            print("INCOMPLETE:", name)
            continue
        dev = parse_metrics(dev_tail[-1])
        test = parse_metrics(test_tail[-1])
        curve = []
        for epoch, loss, block in re.findall(
                r"Epoch\s+(\d+)\s+loss=([0-9.eE+-]+).*?dev=\((.*?)\)", text, re.S):
            values = parse_metrics(block)
            curve.append({"epoch": int(epoch), "loss": float(loss),
                          "dev": {k: v for k, v in values.items() if k in METRIC_KEYS}})
        curves[name] = curve
        best_epoch = None
        # ReChorus reports the epoch corresponding to the loaded best checkpoint.
        best_matches = re.findall(r"Best Iter\(dev\)=\s*(\d+)", text)
        if best_matches:
            best_epoch = int(best_matches[-1])
        row = {"name": name, "suite": cfg["suite"], "dataset": dataset, "model": model,
               "dev": dev, "test": test, "best_epoch": best_epoch,
               "epochs_recorded": len(curve), "duration_seconds": duration_seconds(text)}
        if curve:
            row["first_epoch_loss"] = curve[0]["loss"]
            row["last_epoch_loss"] = curve[-1]["loss"]
        summary.append(row)
        print(name, "best_epoch=", best_epoch, "dev=", dev, "test=", test,
              "time=", row["duration_seconds"])
    (RESULT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULT_DIR / "curves.json").write_text(
        json.dumps(curves, indent=2, ensure_ascii=False), encoding="utf-8")
    with (RESULT_DIR / "results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "suite", "dataset", "model", "best_epoch"] +
                        ["dev_" + k for k in METRIC_KEYS] +
                        ["test_" + k for k in METRIC_KEYS] + ["duration_seconds"])
        for row in summary:
            writer.writerow([row["name"], row["suite"], row["dataset"], row["model"], row["best_epoch"]] +
                            [row["dev"].get(k) for k in METRIC_KEYS] +
                            [row["test"].get(k) for k in METRIC_KEYS] + [row["duration_seconds"]])
    print("Wrote summary.json, curves.json, results.csv")


if __name__ == "__main__":
    main()
