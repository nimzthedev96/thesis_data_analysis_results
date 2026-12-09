"""Data loading and cleaning functions for the thesis analysis."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DEFAULT_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "responses.csv"
# Every survey CSV (raw and processed) is semicolon-separated cp1252.
CSV_OPTIONS = {"sep": ";", "encoding": "cp1252"}
TIMESTAMP_COLUMN = "Timestamp"
ATTENTION_CHECK_COLUMN = (
    'This is an attention check. Please select "Never Verify"  (1) for this question.'
)
LIKERT_MINIMUM = 1
LIKERT_MAXIMUM = 7
EXPERIENCE_COLUMN = "How many years of professional software engineering experience do you have?"
EXPERIENCE_GROUPS = {
    "Less than 1 year": "junior",
    "1 - 2 years": "junior",
    "3 - 5 years": "middle",
    "6 - 10 years": "senior",
    "More than 10 years": "senior",
}

# These items are phrased in the opposite direction to the corresponding
# reliance/verification constructs and therefore need reverse scoring.
REVERSE_SCORED_COLUMNS = frozenset(
    {
        "I prefer to attempt tasks myself before turning to AI assistance.",
        "I am comfortable working on complex coding tasks without AI assistance.",
        "I accept AI-generated suggestions without reviewing them when under time pressure.",
        "I rarely question AI-generated code if it looks plausible at first glance.",
    }
)

RELIANCE_COLUMNS = (
    "Feature implementation",
    "Debugging",
    "Refactoring",
    "Testing",
    "Documentation",
    "Code review",
    "I use AI coding assistants to complete tasks I would struggle to complete alone.",
    "I would be noticeably less productive without AI coding assistants.",
    "I prefer to attempt tasks myself before turning to AI assistance.",
    "I rely on AI suggestions even when uncertain whether they are correct.",
    "My reliance on AI coding assistants has increased over the past six months.",
    "I am comfortable working on complex coding tasks without AI assistance.",
)
VERIFICATION_COLUMNS = (
    "Feature implementation 2",
    "Debugging 2",
    "Refactoring 2",
    "Testing 2",
    "Documentation 2",
    "Code review 2",
    "I review AI-generated code line by line before accepting it.",
    "I run tests specifically to verify AI-generated code before submitting it.",
    "I can usually identify errors in AI-generated code without running it.",
    "I accept AI-generated suggestions without reviewing them when under time pressure.",
    "I modify AI-generated code before including it in my work, rather than using it as-is.",
    "I rarely question AI-generated code if it looks plausible at first glance.",
    "I apply the same (or more) scrutiny to AI-generated code as to a colleague's code.",
)


def read_survey_csv(path: str | Path) -> pd.DataFrame:
    """Read a survey CSV (raw or processed) with the shared separator and encoding."""
    return pd.read_csv(path, **CSV_OPTIONS)


def load_responses(
    path: str | Path = DEFAULT_DATA_PATH,
    *,
    reverse_scored_columns: set[str] | frozenset[str] = REVERSE_SCORED_COLUMNS,
) -> pd.DataFrame:
    """Load survey responses and reverse-score items. No respondents are excluded.

    The attention-check result is kept as a boolean ``passed_attention_check``
    column for reporting only; it does not filter any rows.
    """
    responses = read_survey_csv(path).dropna(how="all")
    responses.columns = responses.columns.str.strip()
    seen_columns: dict[str, int] = {}
    unique_columns = []
    for column in responses.columns:
        occurrence = seen_columns.get(column, 0) + 1
        seen_columns[column] = occurrence
        unique_columns.append(column if occurrence == 1 else f"{column} {occurrence}")
    responses.columns = unique_columns

    if ATTENTION_CHECK_COLUMN not in responses.columns:
        raise KeyError(f"Missing attention-check column: {ATTENTION_CHECK_COLUMN!r}")

    responses["passed_attention_check"] = pd.to_numeric(
        responses[ATTENTION_CHECK_COLUMN], errors="coerce"
    ).eq(1)
    responses = responses.drop(columns=[ATTENTION_CHECK_COLUMN])

    for column in reverse_scored_columns:
        if column not in responses.columns:
            raise KeyError(f"Missing reverse-scored column: {column!r}")
        responses[column] = (
            LIKERT_MINIMUM
            + LIKERT_MAXIMUM
            - pd.to_numeric(responses[column], errors="raise")
        )

    privacy_notice_columns = [
        column for column in responses.columns if column.startswith("Privacy Notice")
    ]
    responses = responses.drop(columns=[TIMESTAMP_COLUMN, *privacy_notice_columns])
    responses = responses.rename(
        columns={
            column: f"R: {column}"
            for column in RELIANCE_COLUMNS
            if column in responses.columns
        }
        | {
            column: f"V: {column.removesuffix(' 2')}"
            for column in VERIFICATION_COLUMNS
            if column in responses.columns
        }
    )

    for column in responses.columns:
        if column == "passed_attention_check":
            continue
        numeric_values = pd.to_numeric(responses[column], errors="coerce")
        if numeric_values.notna().all():
            responses[column] = numeric_values.astype(int)

    return responses.reset_index(drop=True)


def group_by_experience(responses: pd.DataFrame) -> pd.DataFrame:
    """Replace the experience answer with a junior/middle/senior group."""
    unknown = set(responses[EXPERIENCE_COLUMN]) - EXPERIENCE_GROUPS.keys()
    if unknown:
        raise ValueError(f"Unmapped experience answers: {sorted(unknown)}")
    grouped = responses.copy()
    grouped[EXPERIENCE_COLUMN] = grouped[EXPERIENCE_COLUMN].map(EXPERIENCE_GROUPS)
    return grouped


def save_processed_responses(
    responses: pd.DataFrame,
    directory: str | Path = DEFAULT_DATA_PATH.parents[1] / "processed",
) -> None:
    """Write cleaned_responses.csv and by_experience.csv so they never go out of sync."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    csv_options = {**CSV_OPTIONS, "index": False}
    responses.to_csv(directory / "cleaned_responses.csv", **csv_options)
    group_by_experience(responses).to_csv(directory / "by_experience.csv", **csv_options)
