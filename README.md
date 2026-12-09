# Thesis Data Analysis

Survey analysis of developer reliance on, and verification of, AI coding assistants across junior/middle/senior experience groups (n = 124).

The response data is not published, in line with the survey's privacy notice.

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Run

The raw data file `data/raw/responses.csv` must exist before anything can be run. It is not included in this repository, so the notebooks and `src/data_cleaning.py` only work if you supply it yourself. `data/raw/` and `data/processed/` are git-ignored. Run the notebooks in `notebooks/` in this order, each top to bottom (or `python -m nbconvert --to notebook --execute --inplace notebooks/<name>.ipynb`), then the figure script:

| # | Notebook | Runs | Writes |
|---|----------|------|--------|
| 1 | `data_overview.ipynb` | Cleaning, sample and AI-use description | `data/processed/` (`cleaned_responses.csv`, `by_experience.csv`), `results/tables/sample_*.csv` (description, experience, development domain, AI use duration, assistants used), `results/figures/fig12`-`fig15` |
| 2 | `data_quality.ipynb` | Cronbach's alpha (general items) with item-total correlations, straight-lining flags, distribution checks (skew/kurtosis, Q-Q and histogram data), ceiling/floor rates, power sensitivity analysis | `reliance_alpha_item_table`, `verification_alpha_item_table`, `general_item_total_correlations`, `cronbach_alpha_summary`, `straightliner_flags`, `assumption_checks_by_group`, `assumption_checks_task_items`, `assumption_qq_points`, `assumption_histogram_counts`, `ceiling_floor_rates_by_item`, `power_sensitivity` |
| 3 | `descriptive_baseline.ipynb` | Task descriptives, H1 RM ANOVA across six reliance tasks with post hoc, construct summaries | `reliance_task_descriptives`, `verification_task_descriptives`, `reliance_task_means_ci`, `verification_task_means_ci`, `reliance_tasks_rm_anova`, `reliance_tasks_posthoc`, `composite_descriptives` |
| 4 | `reliance_by_experience.ipynb` | H2a Welch ANOVA + Games-Howell; H2b experience x task mixed ANOVA | `reliance_by_group_welch_anova`, `reliance_by_group_games_howell`, `reliance_mixed_anova_table`, `reliance_mixed_anova_interaction` |
| 5 | `verification_by_experience.ipynb` | H3 Welch ANOVA + Games-Howell on general verification | `verification_by_group_welch_anova`, `verification_by_group_games_howell` |
| 6 | `reliance_verification_by_experience.ipynb` | Group summary, full-sample Pearson r (general items; task-items r as a check) | `reliance_verification_group_summary`, `reliance_verification_correlation_full_sample` |
| 7 | `exploratory.ipynb` | Verification across tasks (RM ANOVA); duration of AI use correlations; verification group x task mixed ANOVA; reliance-verification r per group, heterogeneity Q | `results/exploratory/*.csv` |
| 8 | `careless_screening.ipynb` | Robustness analysis: reruns the 12 tests listed below on the full sample (n = 124) and on the sample without the 3 attention-check failures and 2 low-SD straight-liners (n = 119), and checks the full-sample rows against the main result tables | `careless_sensitivity_summary` |
| 9 | `python scripts/make_figures.py` | Figures (images only) | `results/figures/`, `results/figures/exploratory/` |

(Table names above are `results/tables/<name>.csv` unless a path is given. The robustness results are in `careless_sensitivity_summary.csv`.)

Shared code is in `src/` (`analysis.py` holds the statistical tests).

Notebooks 2-8 and the figure script depend on earlier outputs (e.g. `straightliner_flags.csv`); run them in the order above.

## Scoring and main tests

Item sets are defined once in `src/config.py`. Task items are the first six reliance and first six verification items; general items are reliance items 7-12 and verification items 7-13. Task and general items are never averaged together.

- Reliance RM ANOVA and experience x task mixed ANOVA: reliance task items.
- Welch ANOVA + Games-Howell by experience level, and the full-sample Pearson r between reliance and verification: means of the general items (the task-items-only r is kept as a check).
- Multiple comparisons: Holm adjustment is applied within each of these sets separately: the 15 pairwise paired t-tests between the six reliance task items (`reliance_tasks_posthoc`); and the 15 between the six verification task items (`results/exploratory/verification_tasks_posthoc.csv`, exploratory). The two general-item Welch ANOVAs and the full-sample Pearson r are each tested on their own (unadjusted p). Games-Howell keeps its built-in adjustment over the three group pairs.
- Cronbach's alpha: general reliance and general verification only. `general_item_total_correlations` lists the corrected item-total correlation (reverse-scored items) of all general items and flags those below .30.
- Pairwise effect sizes are Cohen's d. Experience-group pairs use the pooled SD (with 95% CI); paired task comparisons use d_av = mean difference / sqrt((SD1² + SD2²) / 2).

## Robustness analysis (notebook 8)

`analysis.sensitivity_test_rows` returns these 12 tests, each run on both samples; `decision_changed` marks a changed yes/no decision at p < .05:

- H1: reliance RM ANOVA across the six task items (sphericity-corrected).
- H1: paired t-test, documentation vs. code review (Holm over all 15 task pairs).
- H2a: Welch ANOVA and three Games-Howell pairs, general reliance.
- H3: Welch ANOVA and three Games-Howell pairs, general verification.
- H2b: group x task interaction, mixed ANOVA on reliance task items.
- H4: full-sample Pearson r, general reliance vs. general verification.

The verification-task RM ANOVA, the task-items-only r and the exploratory analyses are not rerun.

## Results

- `data/processed/`: cleaned data used by the notebooks (not published; created by `data_overview.ipynb` from the raw data)
- `results/tables/`: main tests, descriptives, reliability, sample description, robustness analysis (`careless_sensitivity_summary`), power sensitivity analysis (`power_sensitivity`)
- `results/exploratory/`: exploratory analyses (verification across tasks, duration of AI use, verification group x task mixed ANOVA, reliance-verification correlation per experience level with heterogeneity Q)
- `results/figures/`: main figures (`fig01`-`fig02`, `fig07`-`fig19`)
- `results/figures/exploratory/`: exploratory figures (`fig03`-`fig06`, `fig20`: reliance-verification correlation per experience level)
