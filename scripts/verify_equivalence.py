# -*- coding: UTF-8 -*-
"""Numerical parity checks against the authors' reference DiffRec code.

Run with the project venv from any directory:
    python scripts/verify_equivalence.py

The reference file is read from work/repos/DiffRec-main (the extracted
assignment archive).  Nothing in the reference tree is modified.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DEFAULT_BUNDLED = ROOT / "reference" / "gaussian_diffusion.py"
OUT = ROOT / "results" / "verification.json"
sys.path.insert(0, str(SRC))

from models.general.DiffRec import GaussianDiffusion  # noqa: E402


def load_reference():
    spec = importlib.util.spec_from_file_location("diffrec_reference", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TinyDenoiser(nn.Module):
    """A deterministic nonlinear network shared by both implementations."""
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, t):
        return torch.tanh(self.proj(x)) + 0.01 * torch.tanh(t.float()).unsqueeze(1)


def max_error(a, b):
    return float((torch.as_tensor(a) - torch.as_tensor(b)).abs().max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=None,
                        help="unmodified authors' gaussian_diffusion.py; bundled copy is default")
    args = parser.parse_args()
    reference = args.reference or DEFAULT_BUNDLED
    global REFERENCE
    REFERENCE = reference.resolve()
    ref = load_reference()
    torch.manual_seed(2023)
    model = TinyDenoiser(7)
    x0 = torch.randint(0, 2, (8, 7)).float()
    errors = {}
    checked = 0

    for scale in (0.01, 0.0001):
        for mean in ("x0", "eps"):
            ours = GaussianDiffusion(mean, "linear-var", scale, 0.0005, 0.005,
                                     5, torch.device("cpu"))
            mean_ref = (ref.ModelMeanType.START_X if mean == "x0"
                        else ref.ModelMeanType.EPSILON)
            original = ref.GaussianDiffusion(mean_ref, "linear-var", scale,
                                              0.0005, 0.005, 5, torch.device("cpu"))
            for name in ("betas", "alphas_cumprod", "alphas_cumprod_prev",
                         "posterior_variance", "posterior_log_variance_clipped",
                         "posterior_mean_coef1", "posterior_mean_coef2",
                         "sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod"):
                errors[f"{scale}/{mean}/{name}"] = max_error(
                    getattr(ours, name), getattr(original, name))
                checked += 1

            ts = torch.tensor([0, 1, 2, 4, 0, 3, 1, 4])
            noise = torch.randn(8, 7)
            errors[f"{scale}/{mean}/q_sample"] = max_error(
                ours.q_sample(x0, ts, noise), original.q_sample(x0, ts, noise))
            checked += 1
            xt = ours.q_sample(x0, ts, noise)
            for name, a, b in zip(
                    ("posterior_mean", "posterior_variance", "posterior_log_variance"),
                    ours.q_posterior_mean_variance(x0, xt, ts),
                    original.q_posterior_mean_variance(x0, xt, ts)):
                errors[f"{scale}/{mean}/{name}"] = max_error(a, b)
                checked += 1
            for idx, value in enumerate(ours.SNR(torch.arange(1, 5))):
                checked += 1
                errors[f"{scale}/{mean}/snr_{idx + 1}"] = max_error(
                    value, original.SNR(torch.tensor(idx + 1)))

            for steps in (0, 3):
                for stochastic in (False, True):
                    torch.manual_seed(77)
                    y_ref = original.p_sample(model, x0, steps, sampling_noise=stochastic)
                    torch.manual_seed(77)
                    y_ours = ours.p_sample(model, x0, steps, sampling_noise=stochastic)
                    key = f"{scale}/{mean}/reverse_{steps}_noise={int(stochastic)}"
                    errors[key] = max_error(y_ref, y_ours)
                    checked += 1

    # Training loss, online timestep history and importance sampling.  Repeat
    # beyond 10 draws per timestep so the multinomial branch is exercised too.
    for mean in ("x0", "eps"):
        ours = GaussianDiffusion(mean, "linear-var", 0.01, 0.0005, 0.005,
                                 5, torch.device("cpu"))
        mean_ref = (ref.ModelMeanType.START_X if mean == "x0"
                    else ref.ModelMeanType.EPSILON)
        original = ref.GaussianDiffusion(mean_ref, "linear-var", 0.01,
                                          0.0005, 0.005, 5, torch.device("cpu"))
        for trial in range(24):
            torch.manual_seed(500 + trial)
            ts_ref, pt_ref = original.sample_timesteps(64, torch.device("cpu"), "importance")
            loss_ref = original.training_losses(model, x0.repeat(8, 1), reweight=True)["loss"]
            torch.manual_seed(500 + trial)
            ts_ours, pt_ours = ours._sample_timesteps(64, torch.device("cpu"), "importance")
            loss_ours = ours.training_losses(model, x0.repeat(8, 1), reweight=True)["loss"]
            for suffix, a, b in (("ts", ts_ours, ts_ref), ("pt", pt_ours, pt_ref),
                                 ("loss", loss_ours, loss_ref)):
                errors[f"train/{mean}/{suffix}/{trial}"] = max_error(a, b)
                checked += 1
        errors[f"train/{mean}/history"] = max_error(ours.Lt_history, original.Lt_history)
        errors[f"train/{mean}/counts"] = max_error(ours.Lt_count, original.Lt_count)
        checked += 2

    tolerance = 1e-6
    worst = max(errors.values())
    passed = worst <= tolerance
    try:
        shown_reference = str(REFERENCE.relative_to(ROOT.parent.resolve()))
    except ValueError:
        shown_reference = str(REFERENCE)
    report = {"reference": shown_reference,
              "device": "cpu", "tolerance_abs": tolerance, "checked_scalars": checked,
              "max_abs_error": worst, "passed": passed, "errors": errors,
              "note": ("reweight=False is an intentional divergence: the reference "
                       "leaves `loss` unbound in that branch; our port returns plain MSE.")}
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("checked", checked, "max_abs_error", worst, "passed", passed)
    print("Wrote", OUT)
    if not passed:
        for key, value in errors.items():
            if value > tolerance:
                print("FAIL", key, value)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
