"""Shared column lists and group mapping for notebooks.

Single source of truth for the post-cleaning ("R: "/"V: "-prefixed) column
names and the junior/middle/senior grouping, derived from the raw-name lists
in :mod:`src.data_cleaning` so the two never drift apart.
"""

from __future__ import annotations

from pathlib import Path

import src.data_cleaning as data_cleaning

# The single file notebooks load for statistical analysis: every respondent,
# grouped into junior/middle/senior. No respondent is excluded; the attention
# check (passed_attention_check column) and the within-person-SD straight-liner
# flag (see notebooks/data_quality.ipynb) are descriptive only; the one reduced
# sample (n = 119) lives in notebooks/careless_screening.ipynb.
ANALYSIS_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "by_experience.csv"

EXPERIENCE_COLUMN = data_cleaning.EXPERIENCE_COLUMN
EXPERIENCE_ORDER = ("junior", "middle", "senior")

RELIANCE_COLUMNS = tuple(f"R: {column}" for column in data_cleaning.RELIANCE_COLUMNS)
VERIFICATION_COLUMNS = tuple(
    f"V: {column.removesuffix(' 2')}" for column in data_cleaning.VERIFICATION_COLUMNS
)

# The four reverse-scored items, under their post-cleaning ("R: "/"V: "-prefixed) names.
REVERSE_SCORED_COLUMNS = frozenset(
    f"R: {column}" if column in data_cleaning.RELIANCE_COLUMNS else f"V: {column.removesuffix(' 2')}"
    for column in data_cleaning.REVERSE_SCORED_COLUMNS
)

# Two separate item sets per construct, never averaged together:
#   task items    = the first six (Feature implementation, Debugging, Refactoring,
#                   Testing, Documentation, Code review);
#   general items = reliance items 7-12 and verification items 7-13 (config order).
RELIANCE_TASK_COLUMNS = RELIANCE_COLUMNS[:6]
VERIFICATION_TASK_COLUMNS = VERIFICATION_COLUMNS[:6]
RELIANCE_GENERAL_COLUMNS = RELIANCE_COLUMNS[6:12]
VERIFICATION_GENERAL_COLUMNS = VERIFICATION_COLUMNS[6:13]
TASK_NAMES = tuple(column.removeprefix("R: ") for column in RELIANCE_TASK_COLUMNS)

LIKERT_COLUMNS = tuple(
    dict.fromkeys(RELIANCE_COLUMNS + VERIFICATION_COLUMNS)
)

# Familiarity: the duration-of-AI-use question, in its four ordered answer
# categories. The position in this tuple + 1 is the 1-4 code used in the
# duration analyses (1 = shortest, 4 = longest).
AI_USE_DURATION_COLUMN = "For how long have you been using AI coding assistants in a professional setting?"
AI_USE_DURATION_ORDER = ("Less than 6 months", "6 - 12 months", "1 - 2 years", "More than 2 years")

# Power: every sensitivity analysis uses this single level (alpha = .05 two-sided).
POWER = 0.80
