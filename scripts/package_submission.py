# -*- coding: utf-8 -*-
"""Build a compact, reviewable submission archive (exclude bulk regenerable outputs).

The course requires a zip named "期末作业-小组编号-成员..." but the group id
is not present in this workspace.  The neutral descriptive name below is a
transparent fallback; a user who knows the id can rename the archive without
changing its contents.  Git hosting credentials/URL are likewise external to
the workspace, so this script never invents a remote repository address.
"""
from pathlib import Path
import hashlib
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT.parents[1] / "期末作业-机器学习理论-DiffRec复现-24334077-梁嘉俊-24334147-杨皓程.zip"
TOP = PROJECT.name

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "work_test"}
SKIP_PREFIXES = ("results/checkpoints/", "data/MIND_Large/")
SKIP_NAMES = {"BaseReader.pkl"}


def excluded(rel: Path) -> bool:
    text = rel.as_posix()
    if any(part in SKIP_DIRS for part in rel.parts):
        return True
    if text.startswith(SKIP_PREFIXES) or rel.suffix in {".pyc", ".pyo"}:
        return True
    if rel.name in SKIP_NAMES or (text.startswith("results/logs/") and rel.name.startswith("rec-")):
        return True
    return False


files = sorted(p for p in PROJECT.rglob("*") if p.is_file() and not excluded(p.relative_to(PROJECT)))
with ZipFile(OUT, "w", compression=ZIP_DEFLATED, compresslevel=9) as zf:
    for path in files:
        rel = path.relative_to(PROJECT)
        zf.write(path, (Path(TOP) / rel).as_posix())

with ZipFile(OUT) as zf:
    bad = zf.testzip()
    assert bad is None, f"corrupt member: {bad}"
    names = zf.namelist()
    for required in [
        "README.md",
        "RESULTS.md",
        "作业报告_DiffRec复现.docx",
        "作业报告_DiffRec复现.pdf",
        "results/summary.json",
        "results/robustness.json",
        "results/curves.json",
        "results/verification.json",
        "results/user_significance.json",
        "report/figures/fig_robustness.png",
        "report/figures/fig_sensitivity.png",
        *(f"report/figures/equation_{number:02d}.png" for number in range(1, 10)),
        "report/build_report.py",
        "report/render_equations.py",
        "scripts/analyze_robustness.py",
        "scripts/analyze_user_significance.py",
        "scripts/export_per_user_metrics.py",
        "scripts/register_upgrade_experiments.py",
        "scripts/register_sensitivity_experiments.py",
        "results/logs/diffrec_ml1m_t5.log",
        "results/logs/diffrec_ml1m_t5_seed43.log",
        "results/logs/diffrec_grocery_t5_seed44.log",
        "results/logs/bprmf_ml1m_seed43.log",
        "results/logs/bprmf_ml1m_seed44.log",
        "results/logs/bprmf_grocery_seed43.log",
        "results/logs/bprmf_grocery_seed44.log",
        "results/logs/lightgcn_grocery_seed43.log",
        "results/logs/lightgcn_grocery_seed44.log",
        "results/logs/lightgcn_ml1m.log",
        "results/logs/lightgcn_ml1m_ext100.log",
        "results/logs/diffrec_ml1m_t2.log",
        "results/logs/diffrec_ml1m_t10.log",
        "results/logs/diffrec_ml1m_t5_sampling1.log",
        "results/logs/diffrec_ml1m_t5_sampling2.log",
        "results/per_user/diffrec_ml1m_t5.npz",
        "results/per_user/diffrec_grocery_t5.npz",
        "results/per_user/bprmf_grocery.npz",
        "results/console/bprmf_ml1m_seed44.console.txt",
        "RESULTS.md",
        "scripts/make_figures.py",
        "data/MovieLens_1M/train.csv",
        "data/Grocery_and_Gourmet_Food/train.csv",
    ]:
        assert f"{TOP}/{required}" in names, required
    for forbidden in ("results/checkpoints/", "work_test/", "BaseReader.pkl", "/rec-"):
        assert not any(forbidden in n for n in names), forbidden

print(f"Archive: {OUT}")
print(f"Files: {len(files)}; compressed bytes: {OUT.stat().st_size:,}")
digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
(OUT.parent / "提交压缩包.sha256").write_text(f"{digest}  {OUT.name}\n", encoding="utf-8")
print(f"SHA-256: {digest}")
