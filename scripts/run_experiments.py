# -*- coding: UTF-8 -*-
"""Run the reproducible formal experiments and keep each command/log.

Usage (from the project root):
    python scripts/run_experiments.py --suite diffrec
    python scripts/run_experiments.py --suite baselines
    python scripts/run_experiments.py --suite all

The script expects ``results/configs.json`` and runs from ``src`` because
ReChorus resolves dataset paths relative to that directory.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="diffrec",
                        choices=["diffrec", "baselines", "ablations", "sensitivity", "all"])
    parser.add_argument("--only", default="", help="Comma-separated experiment names.")
    options = parser.parse_args()

    configs = json.loads((ROOT / "results" / "configs.json").read_text(encoding="utf-8"))
    only = {name for name in options.only.split(",") if name}
    log_dir = ROOT / "results" / "logs"
    console_dir = ROOT / "results" / "console"
    log_dir.mkdir(parents=True, exist_ok=True)
    console_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    for cfg in configs:
        name = cfg["name"]
        if options.suite != "all" and cfg["suite"] != options.suite:
            continue
        if only and name not in only:
            continue
        log_path = log_dir / (name + ".log")
        console_path = console_dir / (name + ".console.txt")
        model_path = ROOT / "results" / "checkpoints" / (name + ".pt")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        # Inference-only variants (for example T-prime sensitivity) reuse an
        # already trained checkpoint.  Copy it so --train 0 --load 1 follows
        # the normal per-run model_path without overwriting the source run.
        checkpoint_from = cfg.get("checkpoint_from")
        if checkpoint_from:
            source = ROOT / "results" / "checkpoints" / (checkpoint_from + ".pt")
            if not source.exists():
                raise FileNotFoundError("checkpoint_from run is missing: %s" % source)
            shutil.copyfile(source, model_path)
        cmd = [sys.executable, "main.py"]
        cmd.extend(cfg["args"])
        cmd.extend([
            "--path", "../data/", "--num_workers", "0", "--verbose", "10",
            "--log_file", "../results/logs/" + name + ".log",
            "--model_path", "../results/checkpoints/" + name + ".pt",
            "--save_final_results", "0", "--regenerate", "1",
        ])
        print("=" * 78, flush=True)
        print("Running", name, flush=True)
        print(" ".join(cmd), flush=True)
        start = time.time()
        with console_path.open("w", encoding="utf-8") as out:
            proc = subprocess.run(cmd, cwd=str(SRC), env=env, stdout=out,
                                  stderr=subprocess.STDOUT)
        elapsed = time.time() - start
        print("Return code %d; elapsed %.1f s" % (proc.returncode, elapsed), flush=True)
        if proc.returncode != 0:
            print("FAILED. See", console_path, flush=True)
            raise SystemExit(proc.returncode)

    subprocess.run([sys.executable, str(ROOT / "scripts" / "summarize_results.py")],
                   cwd=str(ROOT), check=True)
    print("Requested suite finished.", flush=True)


if __name__ == "__main__":
    main()
