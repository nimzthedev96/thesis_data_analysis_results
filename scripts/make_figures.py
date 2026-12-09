"""Generate all thesis figures from the existing analysis pipeline.

Run from the repository root (or anywhere - the script resolves paths off
its own location):

    python scripts/make_figures.py

Outputs
-------
results/figures/fig01_reliance_distribution.png
results/figures/fig02_verification_distribution.png
results/figures/exploratory/fig03_scatter_junior.png
results/figures/exploratory/fig04_scatter_middle.png
results/figures/exploratory/fig05_scatter_senior.png
results/figures/exploratory/fig06_correlation_barchart.png
results/figures/fig07_reliance_item_profile.png
results/figures/fig08_verification_item_profile.png
results/figures/fig09_pairwise_effect_sizes.png
results/figures/fig10_assumption_qq.png
results/figures/fig11_assumption_histograms.png
results/figures/fig12_experience_distribution.png
results/figures/fig13_development_domain.png
results/figures/fig14_ai_use_duration.png
results/figures/fig15_ai_coding_assistants_used.png
results/figures/fig16_reliance_task_means_ci.png
results/figures/fig17_verification_task_means_ci.png
results/figures/fig18_task_profile_reliance_verification.png
results/figures/fig18a_task_profile_reliance.png
results/figures/fig18b_task_profile_verification.png
results/figures/fig19_group_means_ci.png
results/figures/fig19a_group_means_ci_reliance.png
results/figures/fig19b_group_means_ci_verification.png
results/figures/exploratory/fig20_scatter_by_group.png

Reads (does not write) results/tables/*_task_means_ci.csv, produced by notebooks/descriptive_baseline.ipynb.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.figures import build_all

if __name__ == "__main__":
    build_all()
