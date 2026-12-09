"""Statistical analysis functions for the thesis pipeline.

Every function returns plain dicts/DataFrames so notebooks can both
``display()`` a result and write it straight to a CSV in ``results/``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats
from statsmodels.stats.power import FTestAnovaPower, TTestIndPower

from src import config

ALPHA = 0.05
# Sphericity rule: Huynh-Feldt if the Greenhouse-Geisser epsilon is ABOVE this
# value (strictly), otherwise Greenhouse-Geisser.
SPHERICITY_EPSILON_THRESHOLD = 0.75
STRAIGHTLINER_SD_THRESHOLD = 0.5
CEILING_FLOOR_THRESHOLD_PCT = 15.0
# Corrected item-total correlations strictly below this value are flagged.
ITEM_TOTAL_THRESHOLD = 0.30

def cronbach_alpha(items: pd.DataFrame) -> dict[str, object]:
    """Cronbach's alpha, corrected item-total correlations, and alpha-if-item-deleted.

    Each item-total correlation is "corrected": the item is correlated with the sum of
    the *other* items. ``items`` must already be reverse-scored.
    """
    alpha, ci95 = pg.cronbach_alpha(data=items)
    composite_minus_item = {
        column: items[column].corr(items.drop(columns=[column]).sum(axis=1))
        for column in items.columns
    }
    alpha_if_deleted = {
        column: pg.cronbach_alpha(data=items.drop(columns=[column]))[0]
        for column in items.columns
    }
    item_table = pd.DataFrame(
        {
            "item_total_correlation": pd.Series(composite_minus_item),
            "alpha_if_item_deleted": pd.Series(alpha_if_deleted),
        }
    )
    return {
        "alpha": float(alpha),
        "ci95_low": float(ci95[0]),
        "ci95_high": float(ci95[1]),
        "item_table": item_table,
    }


def item_total_table(
    scales: dict[str, pd.DataFrame], reverse_scored_columns: Sequence[str], threshold: float = ITEM_TOTAL_THRESHOLD
) -> pd.DataFrame:
    """One row per item across ``scales`` (label -> reverse-scored items), with low item-total correlations flagged."""
    frames = []
    for scale, items in scales.items():
        result = cronbach_alpha(items)
        item_table = result["item_table"]
        correlation = item_table["item_total_correlation"]
        frames.append(
            pd.DataFrame(
                {
                    "scale": scale,
                    "item": item_table.index,
                    "reverse_scored": np.where(item_table.index.isin(list(reverse_scored_columns)), "yes", "no"),
                    "corrected_item_total_correlation": correlation.to_numpy(),
                    "below_threshold_30": np.where(correlation < threshold, "yes", "no"),
                    "alpha_if_item_deleted": item_table["alpha_if_item_deleted"].to_numpy(),
                    "scale_alpha": result["alpha"],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def unreverse_items(
    likert_items: pd.DataFrame, reverse_scored_columns: Sequence[str], lo: int = 1, hi: int = 7
) -> pd.DataFrame:
    """Undo reverse-scoring on the given columns, restoring respondents' raw answers.

    Straight-lining should be judged on what a respondent actually typed, not on
    scores already flipped for a handful of negatively worded items - flipping
    masks a respondent who, e.g., answered 7 to every item regardless of wording.
    """
    raw_items = likert_items.copy()
    for column in reverse_scored_columns:
        raw_items[column] = lo + hi - raw_items[column]
    return raw_items


def flag_straightliners(likert_items: pd.DataFrame, sd_threshold: float = STRAIGHTLINER_SD_THRESHOLD) -> pd.DataFrame:
    """Flag respondents whose within-person SD across all Likert items is near zero."""
    within_person_sd = likert_items.std(axis=1, ddof=1)
    return pd.DataFrame(
        {
            "within_person_sd": within_person_sd,
            "is_straightliner": within_person_sd < sd_threshold,
        }
    )


def assumption_checks_by_group(
    data: pd.DataFrame,
    score_columns: dict[str, str],
    group_col: str,
    group_order: Sequence[str],
    histogram_bin_width: float = 0.5,
) -> dict[str, pd.DataFrame]:
    """Descriptive distribution checks of composite scores, per group.

    Returns three tables: ``summary`` (n, mean, SD, sample skew, sample excess
    kurtosis), ``qq`` (the points of a normal Q-Q plot) and
    ``histogram`` (counts per bin on the 1-7 scale). These checks are
    descriptive only - no test choice downstream depends on them. ``score_columns``
    maps a construct label to its column in ``data``.
    """
    edges = np.arange(1, 7 + histogram_bin_width / 2, histogram_bin_width)
    summary_rows, qq_frames, histogram_rows = [], [], []
    for construct, column in score_columns.items():
        for group_name in group_order:
            values = data.loc[data[group_col] == group_name, column].dropna().to_numpy(dtype=float)
            mean, sd = float(values.mean()), float(values.std(ddof=1))
            summary_rows.append(
                {
                    "construct": construct,
                    "group": group_name,
                    "n": len(values),
                    "mean": mean,
                    "sd": sd,
                    "skew": float(stats.skew(values, bias=False)),
                    "excess_kurtosis": float(stats.kurtosis(values, fisher=True, bias=False)),
                }
            )
            (theoretical, ordered), _ = stats.probplot(values, dist="norm")
            qq_frames.append(
                pd.DataFrame(
                    {
                        "construct": construct,
                        "group": group_name,
                        "theoretical_quantile": theoretical,
                        "observed": ordered,
                        "group_mean": mean,
                        "group_sd": sd,
                    }
                )
            )
            counts, _ = np.histogram(values, bins=edges)
            for low, high, count in zip(edges[:-1], edges[1:], counts):
                histogram_rows.append(
                    {"construct": construct, "group": group_name, "bin_low": low, "bin_high": high, "count": int(count)}
                )
    return {
        "summary": pd.DataFrame(summary_rows),
        "qq": pd.concat(qq_frames, ignore_index=True),
        "histogram": pd.DataFrame(histogram_rows),
    }


def ceiling_floor_rates(data: pd.DataFrame, columns: Sequence[str], lo: int = 1, hi: int = 7) -> pd.DataFrame:
    """Percentage of responses at the scale minimum/maximum per column."""
    rows = []
    for column in columns:
        series = data[column]
        rows.append(
            {
                "column": column,
                "floor_pct": float((series == lo).mean() * 100),
                "ceiling_pct": float((series == hi).mean() * 100),
            }
        )
    return pd.DataFrame(rows).set_index("column")


# ---------------------------------------------------------------------------
# Sphericity correction for within-participant F tests
# ---------------------------------------------------------------------------


def gg_epsilon_by_hand(wide: pd.DataFrame, groups: Sequence | None = None) -> float:
    """Greenhouse-Geisser epsilon computed directly from the covariance matrix.

    ``wide`` is respondents x conditions. With ``groups`` (one label per row) the
    group means are removed from every condition first, i.e. the pooled
    within-group covariance matrix is used (what a mixed design needs).
    Independent of pingouin; used to verify pingouin's ``eps``.
    """
    values = wide.to_numpy(dtype=float)
    if groups is not None:
        frame = pd.DataFrame(values)
        values = (frame - frame.groupby(np.asarray(groups)).transform("mean")).to_numpy()
    k = values.shape[1]
    if k <= 2:
        return 1.0
    covariance = np.cov(values, rowvar=False)
    centring = np.eye(k) - np.ones((k, k)) / k
    doubly_centred = centring @ covariance @ centring
    return float(np.trace(doubly_centred) ** 2 / ((k - 1) * np.trace(doubly_centred @ doubly_centred)))


def huynh_feldt_epsilon(eps_gg: float, error_df_between: float, n_levels: int) -> float:
    """Huynh-Feldt epsilon from the Greenhouse-Geisser epsilon, capped at 1.

    ``error_df_between`` is the between-subjects error df: N - 1 for a pure
    repeated-measures design, N - g (g = number of groups) for a mixed design.
    ``n_levels`` is the number of repeated conditions. For g = 1 this is the
    textbook (N (k-1) eps - 2) / ((k-1) (N - 1 - (k-1) eps)).
    """
    if n_levels <= 2:
        return 1.0
    df = n_levels - 1
    numerator = (error_df_between + 1) * df * eps_gg - 2
    denominator = df * (error_df_between - df * eps_gg)
    return float(min(numerator / denominator, 1.0))


def choose_sphericity_correction(
    eps_gg: float, eps_hf: float, threshold: float = SPHERICITY_EPSILON_THRESHOLD
) -> tuple[str, float]:
    """Huynh-Feldt if eps_gg > threshold (strictly), otherwise Greenhouse-Geisser."""
    if eps_gg > threshold:
        return "Huynh-Feldt", eps_hf
    return "Greenhouse-Geisser", eps_gg


def sphericity_corrected_test(
    f_value: float, df1: float, df2: float, eps_gg: float, eps_hf: float, n_levels: int
) -> dict[str, object]:
    """Apply the sphericity rule to one within-participant F test.

    Returns both epsilons, the correction used, the corrected df and p, and the
    Greenhouse-Geisser df and p in separate ``*_gg`` fields. With fewer than three
    conditions sphericity is trivially met and nothing is corrected.
    """
    if n_levels < 3:
        name, eps_used = "none (2 levels)", 1.0
    else:
        name, eps_used = choose_sphericity_correction(eps_gg, eps_hf)
    return {
        "eps_gg": float(eps_gg),
        "eps_hf": float(eps_hf),
        "correction_used": name,
        "df1_corrected": eps_used * df1,
        "df2_corrected": eps_used * df2,
        "p_corrected": float(stats.f.sf(f_value, eps_used * df1, eps_used * df2)),
        "df1_gg": eps_gg * df1,
        "df2_gg": eps_gg * df2,
        "p_gg": float(stats.f.sf(f_value, eps_gg * df1, eps_gg * df2)),
    }


SPHERICITY_COLUMNS = [
    "eps_gg", "eps_hf", "correction_used", "df1_corrected", "df2_corrected", "p_corrected",
    "df1_gg", "df2_gg", "p_gg",
]
# pingouin's Mauchly output, dropped from the returned ANOVA tables.
MAUCHLY_COLUMNS = ["sphericity", "W_spher", "p_spher"]


def _check_close(label: str, value: float, reference: float, tolerance: float = 1e-8) -> None:
    if not np.isclose(value, reference, atol=tolerance, rtol=0):
        raise AssertionError(f"{label}: {value!r} does not match the hand computation {reference!r}")


def _attach_sphericity_columns(table: pd.DataFrame, results_by_row: dict[int, dict[str, object]]) -> pd.DataFrame:
    """Add ``SPHERICITY_COLUMNS`` to ``table``; rows without a corrected test stay empty."""
    table = table.copy()
    for column in SPHERICITY_COLUMNS:
        table[column] = pd.Series(
            {row: result[column] for row, result in results_by_row.items()},
            dtype=object if column == "correction_used" else float,
        ).reindex(table.index)
    return table


def repeated_measures_test(
    long_data: pd.DataFrame, dv: str, within: str, subject: str, padjust: str = "none", effsize: str = "np2"
) -> dict[str, object]:
    """Sphericity-corrected RM ANOVA plus pairwise paired t-tests.

    ``padjust`` is passed to ``pingouin.pairwise_tests`` and applies within this one set of pairs;
    with the default ``"none"`` the pairwise p-values are unadjusted. ``effsize`` is passed to
    ``pingouin.rm_anova`` (default ``"np2"``, partial eta squared) and names its column.
    The pairwise ``cohens_d`` is d_av: mean difference / sqrt((SD_A^2 + SD_B^2) / 2).

    The correction follows :func:`choose_sphericity_correction` (Huynh-Feldt if the
    Greenhouse-Geisser epsilon is above .75, else Greenhouse-Geisser; Mauchly's
    test is not used). The returned ``rm_anova`` table keeps pingouin's columns
    (including its Greenhouse-Geisser ``p_GG_corr``) except ``MAUCHLY_COLUMNS``,
    and adds ``SPHERICITY_COLUMNS``. pingouin's epsilons are checked against a
    covariance-matrix computation done by hand.
    """
    rm_anova = pg.rm_anova(
        data=long_data, dv=dv, within=within, subject=subject, correction=True, detailed=True, effsize=effsize
    )
    posthoc = pg.pairwise_tests(
        data=long_data, dv=dv, within=within, subject=subject, padjust=padjust, effsize="cohen"
    ).rename(columns={"cohen": "cohens_d"})

    wide = long_data.pivot(index=subject, columns=within, values=dv)
    n_subjects, n_levels = wide.shape
    task_index = rm_anova.index[rm_anova["Source"] == within][0]
    task_row = rm_anova.loc[task_index]
    error_row = rm_anova.loc[rm_anova["Source"] == "Error"].iloc[0]

    if n_levels < 3:
        eps_gg = eps_hf = 1.0
    else:
        eps_gg = float(task_row["eps"])
        eps_hf = float(pg.epsilon(long_data, dv=dv, within=within, subject=subject, correction="hf"))
        _check_close("Greenhouse-Geisser epsilon", eps_gg, gg_epsilon_by_hand(wide))
        _check_close("Huynh-Feldt epsilon", eps_hf, huynh_feldt_epsilon(eps_gg, n_subjects - 1, n_levels))

    corrected = sphericity_corrected_test(
        float(task_row["F"]), float(task_row["DF"]), float(error_row["DF"]), eps_gg, eps_hf, n_levels
    )
    rm_anova = _attach_sphericity_columns(rm_anova, {task_index: corrected})
    rm_anova = rm_anova.drop(columns=MAUCHLY_COLUMNS, errors="ignore")

    return {
        "rm_anova": rm_anova,
        "posthoc": posthoc,
        "sphericity": corrected,
    }


def cohens_d_ci(cohens_d: float, n_x: int, n_y: int, confidence: float = 0.95) -> tuple[float, float]:
    """95% CI for an independent-groups Cohen's d via ``pingouin.compute_esci``, rounded to 4 decimals."""
    low, high = pg.compute_esci(
        stat=cohens_d, nx=int(n_x), ny=int(n_y), eftype="cohen", confidence=confidence, decimals=4
    )
    return float(low), float(high)


def _eta_squared(data: pd.DataFrame, dv: str, group_col: str) -> float:
    """Eta-squared from the classical one-way ANOVA sum-of-squares decomposition.

    Reported alongside Welch's F/p (which is robust to heteroscedasticity but
    does not itself have a single agreed effect size).
    """
    groups = [group[dv].to_numpy() for _, group in data.groupby(group_col)]
    grand_mean = data[dv].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    return float(ss_between / (ss_between + ss_within))


def group_comparison(data: pd.DataFrame, dv: str, group_col: str) -> dict[str, object]:
    """Welch ANOVA + Games-Howell.

    Always compares all pairs of groups present in ``group_col``. ``cohens_d`` uses
    the pooled SD of the two groups. pingouin returns it without a confidence
    interval, so one is added per pair (see :func:`cohens_d_ci`).
    """
    welch = pg.welch_anova(data=data, dv=dv, between=group_col)
    games_howell = pg.pairwise_gameshowell(data=data, dv=dv, between=group_col, effsize="cohen").rename(
        columns={"cohen": "cohens_d"}
    )

    sizes = data.groupby(group_col)[dv].size()
    ci_low, ci_high = [], []
    for _, row in games_howell.iterrows():
        low, high = cohens_d_ci(row["cohens_d"], sizes[row["A"]], sizes[row["B"]])
        ci_low.append(low)
        ci_high.append(high)
    games_howell = games_howell.assign(cohens_d_ci_low=ci_low, cohens_d_ci_high=ci_high)

    return {
        "welch_anova": welch,
        "games_howell": games_howell,
        "eta_squared": _eta_squared(data, dv, group_col),
    }


def mixed_anova_report(long_data: pd.DataFrame, dv: str, within: str, between: str, subject: str) -> dict[str, object]:
    """Group (between) x task (within) mixed ANOVA, reporting the within effect and interaction.

    Uses ``pingouin.mixed_anova``. pingouin only applies a
    Greenhouse-Geisser correction, so the sphericity rule of
    :func:`choose_sphericity_correction` is applied here to both within-subject
    terms (task and interaction share one epsilon, estimated from the pooled
    within-group covariance matrix). The Huynh-Feldt epsilon uses N - g as the
    between-subjects error df and is verified against a by-hand computation.
    ``interaction_p`` is the rule-based corrected p; the Greenhouse-Geisser
    version is kept in ``interaction_p_gg``.
    """
    result = pg.mixed_anova(
        data=long_data, dv=dv, within=within, subject=subject, between=between, correction=True
    )
    wide = long_data.pivot(index=subject, columns=within, values=dv)
    group_of_subject = long_data.drop_duplicates(subject).set_index(subject)[between].reindex(wide.index)
    n_levels = wide.shape[1]
    error_df_between = len(wide) - group_of_subject.nunique()
    within_index = result.index[result["Source"] == within][0]
    interaction_index = result.index[result["Source"].str.contains("Interaction")][0]

    if n_levels < 3:
        eps_gg = eps_hf = 1.0
    else:
        eps_gg = float(result.loc[within_index, "eps"])
        _check_close("Greenhouse-Geisser epsilon", eps_gg, gg_epsilon_by_hand(wide, group_of_subject))
        eps_hf = huynh_feldt_epsilon(eps_gg, error_df_between, n_levels)

    corrected = {
        index: sphericity_corrected_test(
            float(result.loc[index, "F"]),
            float(result.loc[index, "DF1"]),
            float(result.loc[index, "DF2"]),
            eps_gg,
            eps_hf,
            n_levels,
        )
        for index in (within_index, interaction_index)
    }
    table = _attach_sphericity_columns(result, corrected)
    table = table.drop(columns=MAUCHLY_COLUMNS, errors="ignore")
    interaction = corrected[interaction_index]
    return {
        "method": "pingouin.mixed_anova",
        "table": table,
        "interaction_p": interaction["p_corrected"],
        "interaction_p_gg": interaction["p_gg"],
        "interaction_significant": bool(interaction["p_corrected"] < ALPHA),
    }


def correlation_with_ci(x: Sequence[float], y: Sequence[float], method: str = "pearson") -> dict[str, float]:
    """Correlation with Fisher-z 95% CI (pearson), or a rank correlation (spearman, used for ordinal codes).

    ``pg.corr`` also returns a CI for Spearman; it is passed through unchanged, but only the
    Pearson (Fisher-z) interval is reported in the result tables.
    """
    result = pg.corr(x, y, method=method)
    ci_low, ci_high = result["CI95"].iloc[0]
    return {
        "n": int(result["n"].iloc[0]),
        "r": float(result["r"].iloc[0]),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value": float(result["p_val"].iloc[0]),
    }


def heterogeneity_of_correlations(r_values: Sequence[float], n_values: Sequence[int]) -> dict[str, float]:
    """Omnibus test of equality across k independent correlations (k >= 2).

    Q = sum_i w_i * (z_i - zbar)^2, with z_i = arctanh(r_i), w_i = n_i - 3, and
    zbar the w-weighted mean of the z_i. Q ~ chi-square(k - 1) under the null
    that all k correlations are equal.
    """
    z_values = np.arctanh(np.asarray(r_values, dtype=float))
    weights = np.asarray(n_values, dtype=float) - 3
    z_bar = np.average(z_values, weights=weights)
    q_statistic = float(np.sum(weights * (z_values - z_bar) ** 2))
    degrees_of_freedom = len(r_values) - 1
    p_value = float(stats.chi2.sf(q_statistic, degrees_of_freedom))
    return {"Q": q_statistic, "df": degrees_of_freedom, "p_value": p_value}


def task_means_ci(data: pd.DataFrame, columns: Sequence[str], labels: Sequence[str], confidence: float = 0.95) -> pd.DataFrame:
    """Mean, SD, SE and t-based CI of the mean for each task column, tasks ordered high to low.

    ``CI = mean +/- t(1 - alpha/2, n - 1) * sd / sqrt(n)`` per task (n = non-missing answers).
    Ties in the mean keep the order of ``columns``. Returns a DataFrame with a ``rank`` column
    (1 = highest mean).
    """
    rows = []
    for column, label in zip(columns, labels):
        values = data[column].dropna().to_numpy(dtype=float)
        n = len(values)
        mean, sd = values.mean(), values.std(ddof=1)
        se = sd / np.sqrt(n)
        t_critical = stats.t.ppf(1 - (1 - confidence) / 2, n - 1)
        rows.append(
            {
                "task": label,
                "n": n,
                "mean": mean,
                "sd": sd,
                "se": se,
                "df": n - 1,
                "t_critical": t_critical,
                "ci95_low": mean - t_critical * se,
                "ci95_high": mean + t_critical * se,
            }
        )
    table = pd.DataFrame(rows).sort_values("mean", ascending=False, kind="stable").reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table


def minimum_detectable_d(n1: int, n2: int, alpha: float = ALPHA, power: float = config.POWER) -> float:
    """Smallest two-sample Cohen's d detectable at the given alpha/power."""
    return float(
        TTestIndPower().solve_power(
            effect_size=None, nobs1=n1, ratio=n2 / n1, alpha=alpha, power=power, alternative="two-sided"
        )
    )


def minimum_detectable_f(n_total: int, k_groups: int = 3, alpha: float = ALPHA, power: float = config.POWER) -> float:
    """Smallest one-way ANOVA Cohen's f detectable at the given alpha/power."""
    return float(
        FTestAnovaPower().solve_power(effect_size=None, nobs=n_total, alpha=alpha, power=power, k_groups=k_groups)
    )


def minimum_detectable_r(n: int, alpha: float = ALPHA, power: float = config.POWER) -> float:
    """Smallest absolute Pearson r (against r = 0) detectable at the given alpha/power, via Fisher z.

    ``r = tanh((z_(1-alpha/2) + z_power) / sqrt(n - 3))``.
    """
    return float(np.tanh((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) / np.sqrt(n - 3)))


def ordinal_code(series: pd.Series, order: Sequence[str]) -> pd.Series:
    """Code ordered answer categories as 1..k by their position in ``order`` (unknown answers raise)."""
    mapping = {label: position for position, label in enumerate(order, start=1)}
    unknown = set(series.dropna()) - mapping.keys()
    if unknown:
        raise ValueError(f"Answers not in the expected order list: {sorted(unknown)}")
    return series.map(mapping)


SENSITIVITY_ROW_COLUMNS = [
    "hypothesis", "test", "statistic_name", "effect_size_name", "decision_basis",
    "n", "statistic", "df1", "df2", "p_value", "effect_size", "ci95_low", "ci95_high", "significant_at_05",
]


def _yes_no(p_value: float) -> str:
    return "yes" if p_value < ALPHA else "no"


def sensitivity_test_rows(
    sample: pd.DataFrame, group_col: str = config.EXPERIENCE_COLUMN, group_order: Sequence[str] = config.EXPERIENCE_ORDER
) -> pd.DataFrame:
    """The hypothesis tests that are rerun in the sensitivity analysis, one row per test, on one sample.

    ``sample`` has one row per respondent with the numeric Likert columns and ``group_col``. Rows: the
    reliance RM ANOVA across the six tasks (H1); Welch ANOVA and the three Games-Howell pairs for
    general reliance (H2a) and general verification (H3); the Group x Task mixed-ANOVA
    interaction for reliance (H2b); and the full-sample Pearson r between general reliance and general
    verification. ``significant_at_05`` is yes/no on ``p_value`` (``decision_basis`` says which). The
    composites are the means of the general reliance items (7-12) / general verification items (7-13).
    """
    nan = float("nan")
    sample = sample.reset_index(drop=True)
    group_order = list(group_order)
    n_by_group = sample[group_col].value_counts().to_dict()
    rows: list[dict] = []

    def add(hypothesis, test, statistic_name, n, statistic, df1, df2, p_value,
            effect_size_name="", effect_size=nan, ci95_low=nan, ci95_high=nan):
        rows.append(
            {
                "hypothesis": hypothesis, "test": test, "statistic_name": statistic_name,
                "effect_size_name": effect_size_name,
                "decision_basis": "p_value",
                "n": int(n), "statistic": float(statistic), "df1": float(df1), "df2": float(df2),
                "p_value": float(p_value), "effect_size": float(effect_size),
                "ci95_low": float(ci95_low), "ci95_high": float(ci95_high),
                "significant_at_05": _yes_no(p_value),
            }
        )

    # H1: reliance across the six tasks.
    task_columns = list(config.RELIANCE_TASK_COLUMNS)
    long_reliance = (
        sample[task_columns].reset_index(names="subject")
        .melt(id_vars="subject", value_vars=task_columns, var_name="task", value_name="score")
    )
    rm = repeated_measures_test(long_reliance, "score", "task", "subject", padjust="holm", effsize="np2")
    sph, task_row = rm["sphericity"], rm["rm_anova"].query("Source == 'task'").iloc[0]
    add("H1", "Reliance across tasks, RM ANOVA (sphericity-corrected)", "F", len(sample), task_row["F"],
        sph["df1_corrected"], sph["df2_corrected"], sph["p_corrected"],
        effect_size_name="partial eta-squared", effect_size=task_row["np2"])

    # H1 pairwise: documentation vs code review, paired t-test, Holm over all 15 task pairs.
    posthoc = rm["posthoc"]
    pair = posthoc[(posthoc["A"] == "R: Code review") & (posthoc["B"] == "R: Documentation")].iloc[0]
    add("H1", f"Reliance tasks, paired t-test {pair['A']} vs {pair['B']} (Holm)", "t", len(sample), pair["T"],
        nan, pair["dof"], pair["p_corr"], effect_size_name="Cohen's d (d_av)", effect_size=pair["cohens_d"])

    # H2a / H3: group comparisons of the composites.
    composites = {
        "Reliance": ("H2a", sample[list(config.RELIANCE_GENERAL_COLUMNS)].mean(axis=1)),
        "Verification": ("H3", sample[list(config.VERIFICATION_GENERAL_COLUMNS)].mean(axis=1)),
    }
    for outcome, (hypothesis, composite) in composites.items():
        frame = pd.DataFrame({"score": composite, group_col: sample[group_col]})
        result = group_comparison(frame, "score", group_col)
        welch = result["welch_anova"].iloc[0]
        add(hypothesis, f"{outcome} by group, Welch ANOVA", "F", len(sample), welch["F"], welch["ddof1"], welch["ddof2"],
            welch["p_unc"], effect_size_name="eta-squared", effect_size=result["eta_squared"])
        for _, pair in result["games_howell"].iterrows():
            add(hypothesis, f"{outcome} by group, Games-Howell {pair['A']} vs {pair['B']}", "mean difference",
                n_by_group[pair["A"]] + n_by_group[pair["B"]], pair["diff"], nan, pair["df"], pair["pval"],
                effect_size_name="Cohen's d", effect_size=pair["cohens_d"],
                ci95_low=pair["cohens_d_ci_low"], ci95_high=pair["cohens_d_ci_high"])

    # H2b: Group x Task interaction of the mixed ANOVA (reliance task items).
    for outcome, hypothesis, columns in (
        ("Reliance", "H2b", list(config.RELIANCE_TASK_COLUMNS)),
    ):
        long_data = (
            sample[[group_col] + columns].reset_index(names="subject")
            .melt(id_vars=["subject", group_col], value_vars=columns, var_name="task", value_name="score")
        )
        report = mixed_anova_report(long_data, "score", "task", group_col, "subject")
        row = report["table"].query("Source == 'Interaction'").iloc[0]
        add(hypothesis, f"{outcome}, Group x Task interaction (mixed ANOVA)", "F", len(sample), row["F"],
            row["df1_corrected"], row["df2_corrected"], report["interaction_p"],
            effect_size_name="partial eta-squared", effect_size=row["np2"])

    # Full-sample Pearson r between general reliance and general verification.
    result = correlation_with_ci(composites["Reliance"][1], composites["Verification"][1], method="pearson")
    add("H4", "Pearson r, full sample", "r", result["n"], result["r"], nan, nan, result["p_value"],
        ci95_low=result["ci95_low"], ci95_high=result["ci95_high"])
    return pd.DataFrame(rows, columns=SENSITIVITY_ROW_COLUMNS)


def sensitivity_comparison(
    full_rows: pd.DataFrame, reduced_rows: pd.DataFrame, full_label: str = "full", reduced_label: str = "reduced"
) -> pd.DataFrame:
    """One table: every test with its full-sample and reduced-sample result side by side.

    Value columns are prefixed ``<label>_``; ``decision_changed`` is yes when the yes/no decision
    (``significant_at_05``) differs between the two samples.
    """
    keys = ["hypothesis", "test", "statistic_name", "effect_size_name", "decision_basis"]
    if not full_rows[keys].equals(reduced_rows[keys]):
        raise AssertionError("The two samples do not list the same tests in the same order")
    values = [column for column in SENSITIVITY_ROW_COLUMNS if column not in keys]
    table = full_rows[keys].copy()
    for label, rows in ((full_label, full_rows), (reduced_label, reduced_rows)):
        for column in values:
            table[f"{label}_{column}"] = rows[column].to_numpy()
    table["decision_changed"] = np.where(
        full_rows["significant_at_05"].to_numpy() != reduced_rows["significant_at_05"].to_numpy(), "yes", "no"
    )
    return table


def assert_rows_match_main_table(
    label: str, rows: pd.DataFrame, main: pd.DataFrame, columns: dict[str, str], tolerance: float = 1e-8
) -> None:
    """Raise unless ``rows`` equals ``main`` (same length and order) on every pair in ``columns``.

    ``columns`` maps a column of ``rows`` to the matching column of ``main``. Used to prove that the
    full-sample sensitivity rows are the main result tables, not a near copy of them.
    """
    if len(rows) != len(main):
        raise AssertionError(f"{label}: {len(rows)} sensitivity rows vs {len(main)} main-table rows")
    for new_column, main_column in columns.items():
        for position, (new, old) in enumerate(zip(rows[new_column], main[main_column])):
            if isinstance(old, str) or isinstance(new, str):
                if str(new) != str(old):
                    raise AssertionError(f"{label}, row {position}, {new_column}: {new!r} != main {old!r}")
            else:
                _check_close(f"{label}, row {position}, {new_column}", float(new), float(old), tolerance)
