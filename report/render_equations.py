# -*- coding: utf-8 -*-
"""Render the report's displayed equations as high-resolution assets.

Run with an environment that provides matplotlib (for this project, work/venv):
    python report/render_equations.py

The generated PNGs are committed under report/figures so that
build_report.py itself only needs python-docx and Pillow.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
DPI = 360
FONT_SIZE = 12.5

# One source of truth for the displayed mathematics.  Keeping these as
# mathtext avoids relying on Unicode sub/superscript glyphs in body fonts.
EQUATIONS = {
    1: r"q(x_t\mid x_0)=\mathcal{N}\!\left(x_t;\sqrt{\bar{\alpha}_t}\,x_0,\,(1-\bar{\alpha}_t)\,\mathbf{I}\right)",
    2: r"x_t=\sqrt{\bar{\alpha}_t}\,x_0+\sqrt{1-\bar{\alpha}_t}\,\varepsilon,\qquad \varepsilon\sim\mathcal{N}(0,\mathbf{I})",
    3: r"p_\theta(x_{t-1}\mid x_t,u)=\mathcal{N}\!\left(x_{t-1};\mu_\theta(x_t,t,u),\,\tilde{\beta}_t\mathbf{I}\right)",
    4: r"\mu_\theta(x_t,t,u)=c_1(t)\,\hat{x}_0+c_2(t)\,x_t,\qquad \hat{x}_0=D_\theta(x_t,t,u)",
    5: r"c_1(t)=\frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t}{1-\bar{\alpha}_t},\quad c_2(t)=\frac{\sqrt{\alpha_t}\,(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t},\quad \tilde{\beta}_t=\frac{(1-\bar{\alpha}_{t-1})\,\beta_t}{1-\bar{\alpha}_t}",
    6: r"\mathcal{L}_t=\mathbb{E}_{x_0,\varepsilon}\!\left[\left\|x_0-D_\theta\!\left(\sqrt{\bar{\alpha}_t}\,x_0+\sqrt{1-\bar{\alpha}_t}\,\varepsilon,\,t,\,u\right)\right\|^2\right]",
    7: r"w_1=1;\qquad w_t=s(\bar{\alpha}_{t-1})-s(\bar{\alpha}_t),\quad t=2,\ldots,T",
    8: r"\mathcal{L}_{\mathrm{reweight}}=\mathbb{E}_t\!\left[w_t\,\mathcal{L}_t\right]",
    9: r"p_t\propto\sqrt{\bar{L}_t},\qquad p_t^{\prime}=0.999\,p_t+\frac{0.001}{T}",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rcParams["mathtext.fontset"] = "stix"
    prop = FontProperties(size=FONT_SIZE)
    for number, latex in EQUATIONS.items():
        destination = OUT / f"equation_{number:02d}.png"
        math_to_image(
            "$" + latex + "$",
            str(destination),
            dpi=DPI,
            format="png",
            prop=prop,
        )
        # math_to_image trims tightly to the glyph box.  A small white quiet
        # zone prevents descenders or primes from touching the image edge.
        with Image.open(destination) as rendered:
            padded = Image.new("RGB", (rendered.width + 16, rendered.height + 16), "white")
            padded.paste(rendered.convert("RGB"), (8, 8))
            padded.save(destination)
        print(f"Equation {number}: {destination.name}")


if __name__ == "__main__":
    main()
