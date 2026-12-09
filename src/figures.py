"""All figure logic: styling, helpers, and one make_* function per thesis figure.

scripts/make_figures.py just calls these. Values are read from results/tables/*.csv (and results/exploratory/*.csv)
or the cleaned data; no new statistical tests are implemented here.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

import src.config as config
import src.data_cleaning as data_cleaning

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "results" / "figures"
EXPLORATORY_FIGURES_DIR = FIGURES_DIR / "exploratory"
TABLES_DIR = ROOT / "results" / "tables"
EXPLORATORY_DIR = ROOT / "results" / "exploratory"

# ---------------------------------------------------------------------------
# Group styling (colour-blind-safe Okabe-Ito subset; groups are told apart by
# colour only - every group uses the same filled-circle marker).
# ---------------------------------------------------------------------------

GROUP_ORDER = ("junior", "middle", "senior")
GROUP_LABELS = {"junior": "Junior", "middle": "Middle", "senior": "Senior"}
GROUP_COLORS = {
    "junior": "#0072B2",  # blue
    "middle": "#E69F00",  # orange
    "senior": "#009E73",  # bluish green
}
# Opacity conventions shared by every figure: filled areas (boxes, bars, histogram
# bins) get a translucent fill with a fully opaque outline; plotted points share one alpha.
FILL_ALPHA = 0.5
POINT_ALPHA = 0.7
GROUP_MARKER = "o"

RELIANCE_SCALE_LABEL = "Reliance score (1–7)"
VERIFICATION_SCALE_LABEL = "Verification score (1–7)"
PAGE_WIDTH_IN = 6.5
TICK_FONTSIZE = 9    # tick labels and in-plot annotations
LABEL_FONTSIZE = 10  # axis labels and panel labels

# ---------------------------------------------------------------------------
# Style setup
# ---------------------------------------------------------------------------


def set_apa_style() -> None:
    """Configure matplotlib rcParams for APA-7-style, grayscale-safe figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.5,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "axes.edgecolor": "black",
            "axes.linewidth": 0.8,
            # Italic statistical symbols ($r$, $n$, ...) in the same face as the body text.
            "mathtext.fontset": "custom",
            "mathtext.rm": "sans",
            "mathtext.it": "sans:italic",
            "mathtext.bf": "sans:bold",
        }
    )


def new_figure(width: float = PAGE_WIDTH_IN, height: float = 4.0, ncols: int = 1, nrows: int = 1, **kwargs):
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(width, height), **kwargs)
    return fig, axes


def apa_axes(ax) -> None:
    """Strip top/right spines and apply a light grid (in case rcParams were overridden)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)


def save_figure(fig, name: str, directory: Path = FIGURES_DIR, tight: bool = True) -> dict[str, Path]:
    """Save a figure as a 300 dpi PNG, returning the path.

    ``tight=False`` keeps the exact figure size (used by the APA-sized figures).
    """
    directory.mkdir(parents=True, exist_ok=True)
    png_path = directory / f"{name}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight" if tight else None)
    return {"png": png_path}


def apply_apa7_sizes(fig) -> None:
    """Uniform text sizes: 9 pt tick labels, 10 pt axis labels and panel titles."""
    for ax in fig.axes:
        ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
        ax.xaxis.label.set_fontsize(LABEL_FONTSIZE)
        ax.yaxis.label.set_fontsize(LABEL_FONTSIZE)
        for title in (ax.title, ax._left_title, ax._right_title):
            title.set_fontsize(LABEL_FONTSIZE)


def save_apa_figure(fig, name: str, directory: Path = FIGURES_DIR) -> None:
    apply_apa7_sizes(fig)
    save_figure(fig, name, directory=directory, tight=False)


def group_legend_handles(groups: tuple[str, ...] = GROUP_ORDER, group_n: dict | None = None) -> list[Line2D]:
    """Consistent legend handles (colour only) for the three groups."""
    handles = []
    for group in groups:
        label = GROUP_LABELS[group]
        if group_n is not None and group in group_n:
            label = f"{label} ($n$ = {group_n[group]})"
        handles.append(
            Line2D(
                [0],
                [0],
                color=GROUP_COLORS[group],
                marker=GROUP_MARKER,
                linestyle="none",
                markersize=6,
                label=label,
            )
        )
    return handles


# ---------------------------------------------------------------------------
# Numeric helpers (descriptive statistics only - no new inferential tests)
# ---------------------------------------------------------------------------


def fade_fill(patches, alpha: float = FILL_ALPHA) -> None:
    """Give bars a translucent fill (default ``FILL_ALPHA``) with an opaque outline."""
    for patch in patches:
        r, g, b, _ = patch.get_facecolor()
        patch.set_facecolor((r, g, b, alpha))
        patch.set_edgecolor((r, g, b, 1.0))
        patch.set_linewidth(0.8)


def jitter(n: int, scale: float, seed: int) -> np.ndarray:
    """Deterministic uniform jitter for strip/scatter plots."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-scale, scale, size=n)


# ---------------------------------------------------------------------------
# Mean per task with t-based 95% CI (fig16 / fig17)
# ---------------------------------------------------------------------------


def plot_task_means_ci(table, construct_label: str, scale_label: str, fig_name: str):
    """Horizontal dot-and-whisker plot of per-task means with 95% CIs (highest mean at the top).

    ``table`` is read from ``results/tables/*_task_means_ci.csv`` (written by ``notebooks/descriptive_baseline.ipynb``); ``scale_label`` is the 1-7 anchor text for the axis.
    """
    fig, ax = new_figure(width=PAGE_WIDTH_IN, height=3.0, ncols=1)
    y_positions = np.arange(len(table))[::-1]  # rank 1 at the top

    ax.errorbar(
        table["mean"],
        y_positions,
        xerr=[table["mean"] - table["ci95_low"], table["ci95_high"] - table["mean"]],
        fmt="none",
        ecolor="black",
        capsize=4,
        elinewidth=1.4,
        zorder=2,
    )
    ax.scatter(table["mean"], y_positions, s=36, color="black", zorder=3)
    for y, (_, row) in zip(y_positions, table.iterrows()):
        ax.annotate(
            f"{row['mean']:.2f} [{row['ci95_low']:.2f}, {row['ci95_high']:.2f}]",
            xy=(1.02, y), xycoords=("axes fraction", "data"), ha="left", va="center", fontsize=TICK_FONTSIZE,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(table["task"])
    ax.set_xlim(1, 7)
    ax.set_xticks(range(1, 8))
    ax.set_xlabel(f"Mean {construct_label.lower()} ({scale_label})")
    apa_axes(ax)
    ax.grid(axis="y", visible=False)

    fig.tight_layout()
    save_apa_figure(fig, fig_name)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Data loading (mirrors the notebooks exactly: read the already-cleaned CSV,
# group by experience, cast Likert columns numeric, derive composites as the
# row mean of the configured item columns - no new logic).
# ---------------------------------------------------------------------------


def load_data() -> pd.DataFrame:
    grouped = data_cleaning.read_survey_csv(config.ANALYSIS_DATA_PATH)
    grouped[list(config.LIKERT_COLUMNS)] = grouped[list(config.LIKERT_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    grouped["general_reliance"] = grouped[list(config.RELIANCE_GENERAL_COLUMNS)].mean(axis=1)
    grouped["general_verification"] = grouped[list(config.VERIFICATION_GENERAL_COLUMNS)].mean(axis=1)
    grouped = grouped.rename(columns={config.EXPERIENCE_COLUMN: "experience_group"})

    straightliners = pd.read_csv(TABLES_DIR / "straightliner_flags.csv", index_col=0)
    grouped["is_straightliner"] = straightliners["is_straightliner"].reindex(grouped.index).fillna(False)
    grouped["within_person_sd"] = straightliners["within_person_sd"].reindex(grouped.index)
    return grouped


def group_counts(data: pd.DataFrame, column: str) -> dict[str, int]:
    return data.groupby("experience_group")[column].apply(lambda s: int(s.notna().sum())).to_dict()


# ---------------------------------------------------------------------------
# fig01 / fig02 - composite distributions (one file per construct)
# ---------------------------------------------------------------------------


def make_distribution_figure(
    data: pd.DataFrame, column: str, fig_name: str, scale_label: str
) -> None:
    fig, ax = new_figure(width=PAGE_WIDTH_IN, height=2.6, ncols=1)
    counts = group_counts(data, column)
    positions = np.arange(1, len(GROUP_ORDER) + 1)
    box_data = [data.loc[data["experience_group"] == g, column].dropna().to_numpy() for g in GROUP_ORDER]

    bp = ax.boxplot(
        box_data,
        positions=positions,
        widths=0.45,
        orientation="horizontal",
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.2},
        whiskerprops={"color": "black", "linewidth": 0.8},
        capprops={"color": "black", "linewidth": 0.8},
        boxprops={"linewidth": 0.8},
    )
    for patch, group in zip(bp["boxes"], GROUP_ORDER):
        patch.set_facecolor(to_rgba(GROUP_COLORS[group], FILL_ALPHA))
        patch.set_edgecolor(GROUP_COLORS[group])

    for position, group in zip(positions, GROUP_ORDER):
        values = data.loc[data["experience_group"] == group, column].dropna().to_numpy()
        mean_value = float(values.mean())
        ax.vlines(
            mean_value,
            position - 0.28,
            position + 0.28,
            colors="black",
            linestyles=":",
            linewidth=1.6,
            zorder=4,
            label="Group mean (dotted line)" if group == "junior" else None,
        )

    ax.set_yticks(positions)
    ax.set_yticklabels([f"{GROUP_LABELS[g]}\n($n$ = {counts[g]})" for g in GROUP_ORDER])
    ax.set_ylabel("Experience group")
    ax.set_xlabel(f"{scale_label}")
    ax.set_xlim(1, 7)
    ax.set_ylim(len(GROUP_ORDER) + 0.5, 0.5)  # junior at top
    apa_axes(ax)
    ax.legend(loc="upper left", frameon=False)

    fig.tight_layout()
    save_apa_figure(fig, fig_name)
    plt.close(fig)



# ---------------------------------------------------------------------------
# fig03 / fig04 / fig05 - reliance-verification scatter (one file per group)
# ---------------------------------------------------------------------------


def make_scatter_figure(data: pd.DataFrame, group: str, fig_name: str, correlation_row: pd.Series) -> None:
    subset = data.loc[data["experience_group"] == group, ["general_reliance", "general_verification"]].dropna()
    x = subset["general_reliance"].to_numpy()
    y = subset["general_verification"].to_numpy()
    n = len(x)


    fig, ax = new_figure(width=PAGE_WIDTH_IN, height=4.6, ncols=1)
    x_jit = x + jitter(n, scale=0.06, seed=zlib.crc32(f"{fig_name}-x".encode()))
    y_jit = y + jitter(n, scale=0.06, seed=zlib.crc32(f"{fig_name}-y".encode()))
    ax.scatter(
        x_jit,
        y_jit,
        s=18,
        facecolor="none",
        edgecolor=GROUP_COLORS[group],
        marker=GROUP_MARKER,
        linewidth=0.9,
        alpha=POINT_ALPHA,
    )

    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 50)
    ax.plot(x_line, slope * x_line + intercept, color=GROUP_COLORS[group], linewidth=1.6)

    ax.text(
        0.04,
        0.96,
        f"$r$ = {_r(correlation_row['pearson_r'])}\n"
        f"95% CI [{_r(correlation_row['pearson_ci95_low'])}, {_r(correlation_row['pearson_ci95_high'])}]\n$n$ = {n}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=TICK_FONTSIZE,
    )
    ax.set_xlabel(RELIANCE_SCALE_LABEL)
    ax.set_ylabel(VERIFICATION_SCALE_LABEL)
    ax.set_xlim(0.5, 7.5)
    ax.set_ylim(0.5, 7.5)
    apa_axes(ax)

    fig.tight_layout()
    save_apa_figure(fig, fig_name, directory=EXPLORATORY_FIGURES_DIR)
    plt.close(fig)



# ---------------------------------------------------------------------------
# fig06 - correlation bar chart (r bars with 95% CI and r=0 reference line only)
# ---------------------------------------------------------------------------


def _format_r_tick(value: float, _pos=None) -> str:
    """Tick label without a leading zero and with a true minus sign (e.g. −.6, 0, .2)."""
    text = f"{value:.1f}"
    if float(text) == 0:
        return "0"
    return text.replace("-", "−").replace("0.", ".")


def make_fig06() -> None:
    all_respondents = pd.read_csv(EXPLORATORY_DIR / "reliance_verification_correlation_by_group.csv", index_col="experience_group")

    fig, ax = new_figure(width=PAGE_WIDTH_IN, height=3.0, ncols=1)
    y_positions = np.arange(len(GROUP_ORDER))[::-1]

    for y, group in zip(y_positions, GROUP_ORDER):
        row = all_respondents.loc[group]
        ax.barh(
            y,
            row["pearson_r"],
            height=0.55,
            facecolor=to_rgba(GROUP_COLORS[group], FILL_ALPHA),
            edgecolor=GROUP_COLORS[group],
            linewidth=0.8,
        )
        ax.errorbar(
            [row["pearson_r"]],
            [y],
            xerr=[[row["pearson_r"] - row["pearson_ci95_low"]], [row["pearson_ci95_high"] - row["pearson_r"]]],
            fmt="none",
            ecolor="black",
            capsize=4,
            elinewidth=1.4,
        )

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_positions)
    ax.set_yticklabels([GROUP_LABELS[g] for g in GROUP_ORDER])
    ax.set_xlabel("Pearson $r$ (Reliance–Verification) with 95% CI")
    ax.xaxis.set_major_formatter(FuncFormatter(_format_r_tick))
    ax.set_xlim(all_respondents["pearson_ci95_low"].min() - 0.1, all_respondents["pearson_ci95_high"].max() + 0.1)
    apa_axes(ax)
    ax.grid(axis="y", visible=False)

    fig.tight_layout()
    save_apa_figure(fig, "fig06_correlation_barchart", directory=EXPLORATORY_FIGURES_DIR)
    plt.close(fig)



# ---------------------------------------------------------------------------
# fig07 / fig08 - item-level profile (one file per construct)
# ---------------------------------------------------------------------------

_REVERSED_SHORT_SUFFIX = " (R)"

_SHORT_LABELS: dict[str, str] = {
    "R: Feature implementation": "Feature implementation",
    "R: Debugging": "Debugging",
    "R: Refactoring": "Refactoring",
    "R: Testing": "Testing",
    "R: Documentation": "Documentation",
    "R: Code review": "Code review",
    "R: I use AI coding assistants to complete tasks I would struggle to complete alone.": "Use AI for tasks I'd struggle with",
    "R: I would be noticeably less productive without AI coding assistants.": "Less productive without AI",
    "R: I prefer to attempt tasks myself before turning to AI assistance.": "Prefer to self-attempt first",
    "R: I rely on AI suggestions even when uncertain whether they are correct.": "Rely even when uncertain if correct",
    "R: My reliance on AI coding assistants has increased over the past six months.": "Reliance increased (6 months)",
    "R: I am comfortable working on complex coding tasks without AI assistance.": "Comfortable w/o AI assistance",
    "V: Feature implementation": "Feature implementation",
    "V: Debugging": "Debugging",
    "V: Refactoring": "Refactoring",
    "V: Testing": "Testing",
    "V: Documentation": "Documentation",
    "V: Code review": "Code review",
    "V: I review AI-generated code line by line before accepting it.": "Review line-by-line before accepting",
    "V: I run tests specifically to verify AI-generated code before submitting it.": "Run tests to verify",
    "V: I can usually identify errors in AI-generated code without running it.": "Spot errors without running",
    "V: I accept AI-generated suggestions without reviewing them when under time pressure.": "Accept unreviewed under time pressure",
    "V: I modify AI-generated code before including it in my work, rather than using it as-is.": "Modify before using",
    "V: I rarely question AI-generated code if it looks plausible at first glance.": "Rarely question if plausible",
    "V: I apply the same (or more) scrutiny to AI-generated code as to a colleague's code.": "Same scrutiny as colleague's code",
}


def build_item_labels() -> pd.DataFrame:
    rows = []
    for construct, task_columns, all_columns in (
        ("Reliance", config.RELIANCE_TASK_COLUMNS, config.RELIANCE_COLUMNS),
        ("Verification", config.VERIFICATION_TASK_COLUMNS, config.VERIFICATION_COLUMNS),
    ):
        for column in all_columns:
            item_type = "Task" if column in task_columns else "General"
            reversed_item = column in config.REVERSE_SCORED_COLUMNS
            short_label = _SHORT_LABELS[column]
            if reversed_item and item_type == "General":
                short_label = short_label + _REVERSED_SHORT_SUFFIX
            rows.append(
                {
                    "column": column,
                    "construct": construct,
                    "item_type": item_type,
                    "reverse_scored": reversed_item,
                    "short_label": short_label,
                    "full_wording": column.removeprefix("R: ").removeprefix("V: "),
                }
            )
    table = pd.DataFrame(rows)
    return table


def make_item_profile_figure(
    data: pd.DataFrame, item_labels: pd.DataFrame, construct: str, fig_name: str
) -> None:
    construct_items = item_labels[item_labels["construct"] == construct].copy()
    construct_items = construct_items.sort_values(["item_type"], ascending=[False])  # Task block before General
    columns_in_order = construct_items["column"].tolist()
    n_task = (construct_items["item_type"] == "Task").sum()

    fig, ax = new_figure(width=PAGE_WIDTH_IN, height=5.2, ncols=1)
    y_positions = np.arange(len(columns_in_order))[::-1]
    for y, column in zip(y_positions, columns_in_order):
        for group in GROUP_ORDER:
            mean_value = data.loc[data["experience_group"] == group, column].mean()
            ax.scatter(
                mean_value,
                y,
                color=GROUP_COLORS[group],
                marker=GROUP_MARKER,
                s=32,
                zorder=3,
                edgecolor="black",
                linewidth=0.3,
            )

    ax.axhspan(n_task - 0.5, len(columns_in_order) - 0.5, color="gray", alpha=0.08, zorder=0)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(construct_items["short_label"])
    ax.set_xlim(1, 7)
    ax.set_xlabel(f"Mean {construct.lower()} item score (1–7)")
    apa_axes(ax)
    ax.grid(axis="y", visible=False)
    handles = group_legend_handles(group_n=group_counts(data, "general_reliance"))
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=TICK_FONTSIZE)

    fig.tight_layout()
    save_apa_figure(fig, fig_name)
    plt.close(fig)


# ---------------------------------------------------------------------------
# fig09 - pairwise effect sizes (already a single self-contained figure)
# ---------------------------------------------------------------------------


def make_fig09() -> None:
    reliance_gh = pd.read_csv(TABLES_DIR / "reliance_by_group_games_howell.csv")
    verification_gh = pd.read_csv(TABLES_DIR / "verification_by_group_games_howell.csv")

    pairs = [("junior", "middle"), ("junior", "senior"), ("middle", "senior")]
    pair_labels = {"junior-middle": "Junior vs. Middle", "junior-senior": "Junior vs. Senior", "middle-senior": "Middle vs. Senior"}

    fig, ax = new_figure(width=PAGE_WIDTH_IN, height=3.6, ncols=1)

    rows = []
    for construct, table in (("Reliance", reliance_gh), ("Verification", verification_gh)):
        for a, b in pairs:
            match = table[(table["A"] == a) & (table["B"] == b)].iloc[0]
            rows.append(
                {
                    "construct": construct,
                    "pair": pair_labels[f"{a}-{b}"],
                    "d": match["cohens_d"],
                    "low": match["cohens_d_ci_low"],
                    "high": match["cohens_d_ci_high"],
                }
            )

    forest = pd.DataFrame(rows)
    y_labels = []
    y = 0
    y_ticks = []
    colors = {"Reliance": "#0072B2", "Verification": "#D55E00"}
    markers = {"Reliance": "o", "Verification": "D"}
    for construct in ("Verification", "Reliance"):  # bottom-to-top plot order: Reliance block on top
        block = forest[forest["construct"] == construct]
        for _, row in block.iloc[::-1].iterrows():
            ax.errorbar(
                [row["d"]],
                [y],
                xerr=[[row["d"] - row["low"]], [row["high"] - row["d"]]],
                fmt=markers[construct],
                color=colors[construct],
                markersize=7,
                capsize=4,
                elinewidth=1.3,
                markeredgecolor="black",
                markeredgewidth=0.4,
            )
            y_labels.append(f"{row['pair']} ({construct})")
            y_ticks.append(y)
            y += 1
        y += 0.6

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Cohen's $d$ (pooled SD) with 95% CI")
    apa_axes(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save_apa_figure(fig, "fig09_pairwise_effect_sizes")
    plt.close(fig)



# ---------------------------------------------------------------------------
# fig10 / fig11 - descriptive assumption checks (Q-Q plots and histograms)
# Drawn only from results/tables/assumption_*.csv (written by data_quality.ipynb);
# nothing is recomputed here and nothing downstream depends on these figures.
# ---------------------------------------------------------------------------

ASSUMPTION_CONSTRUCTS = ("Reliance", "Verification")


def make_fig10() -> None:
    fig_name = "fig10_assumption_qq"
    qq = pd.read_csv(TABLES_DIR / "assumption_qq_points.csv")
    summary = pd.read_csv(TABLES_DIR / "assumption_checks_by_group.csv")

    fig, axes = new_figure(
        width=PAGE_WIDTH_IN, height=5.4, nrows=len(ASSUMPTION_CONSTRUCTS), ncols=len(GROUP_ORDER), sharex=True, sharey="row"
    )
    for row, construct in enumerate(ASSUMPTION_CONSTRUCTS):
        for col, group in enumerate(GROUP_ORDER):
            ax = axes[row, col]
            points = qq[(qq["construct"] == construct) & (qq["group"] == group)]
            stats_row = summary[(summary["construct"] == construct) & (summary["group"] == group)].iloc[0]
            ax.scatter(
                points["theoretical_quantile"], points["observed"], s=10, color=GROUP_COLORS[group],
                marker=GROUP_MARKER, alpha=POINT_ALPHA,
            )
            line_x = np.array([points["theoretical_quantile"].min(), points["theoretical_quantile"].max()])
            ax.plot(line_x, stats_row["mean"] + stats_row["sd"] * line_x, color="black", linewidth=0.8, linestyle="--")
            ax.set_title(f"{construct}, {GROUP_LABELS[group]}\n($n$ = {int(stats_row['n'])})", fontsize=LABEL_FONTSIZE)
            apa_axes(ax)
            if col == 0:
                ax.set_ylabel("Observed composite score")
            if row == len(ASSUMPTION_CONSTRUCTS) - 1:
                ax.set_xlabel("Normal quantile")
    fig.tight_layout()
    save_apa_figure(fig, fig_name)
    plt.close(fig)


def make_fig11() -> None:
    fig_name = "fig11_assumption_histograms"
    histogram = pd.read_csv(TABLES_DIR / "assumption_histogram_counts.csv")
    summary = pd.read_csv(TABLES_DIR / "assumption_checks_by_group.csv")

    fig, axes = new_figure(
        width=PAGE_WIDTH_IN, height=5.4, nrows=len(ASSUMPTION_CONSTRUCTS), ncols=len(GROUP_ORDER), sharex=True, sharey=True
    )
    for row, construct in enumerate(ASSUMPTION_CONSTRUCTS):
        for col, group in enumerate(GROUP_ORDER):
            ax = axes[row, col]
            bins = histogram[(histogram["construct"] == construct) & (histogram["group"] == group)]
            stats_row = summary[(summary["construct"] == construct) & (summary["group"] == group)].iloc[0]
            ax.bar(
                bins["bin_low"], bins["count"], width=(bins["bin_high"] - bins["bin_low"]).iloc[0], align="edge",
                facecolor=to_rgba(GROUP_COLORS[group], FILL_ALPHA), edgecolor=GROUP_COLORS[group], linewidth=0.8,
            )
            ax.set_title(f"{construct}, {GROUP_LABELS[group]}\n($n$ = {int(stats_row['n'])})", fontsize=LABEL_FONTSIZE)
            ax.set_xlim(1, 7)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            apa_axes(ax)
            if col == 0:
                ax.set_ylabel("Respondents")
            if row == len(ASSUMPTION_CONSTRUCTS) - 1:
                ax.set_xlabel("Composite score")
    fig.tight_layout()
    save_apa_figure(fig, fig_name)
    plt.close(fig)


# ---------------------------------------------------------------------------
# fig12 - fig15 - sample description bar charts (counts come from the cleaned responses
# ---------------------------------------------------------------------------

RAW_PATH = data_cleaning.DEFAULT_DATA_PATH
EXPERIENCE_ORDER = ["Less than 1 year", "1 - 2 years", "3 - 5 years", "6 - 10 years", "More than 10 years"]
DURATION_ORDER = list(config.AI_USE_DURATION_ORDER)
DURATION_COLUMN = config.AI_USE_DURATION_COLUMN
DOMAIN_COLUMN = "What is your primary development domain?"
ASSISTANT_COLUMN = "What AI coding assistants have you used in a professional setting?"
# Fig13-15 use a colour (teal) that appears nowhere else, so a darker fill than FILL_ALPHA is fine.
DOMAIN_FILL_ALPHA = 0.8
# Same group colours as the verification distribution figure:
# junior = lowest 2 bands, middle = middle band, senior = highest 2 bands.
EXPERIENCE_PALETTE = dict(
    zip(EXPERIENCE_ORDER, [GROUP_COLORS[g] for g in ("junior", "junior", "middle", "senior", "senior")])
)


def _wrap_two_lines(label: str) -> str:
    """Normalise range dashes to an en dash and wrap long labels onto at most two lines."""
    label = str(label).replace(" - ", "–")
    if len(label) <= 12 or " " not in label:
        return label
    spaces = [i for i, ch in enumerate(label) if ch == " "]
    split = min(spaces, key=lambda i: abs(i - len(label) / 2))
    return label[:split] + "\n" + label[split + 1:]


def make_count_figure(
    counts, fig_name: str, xlabel: str, ylabel: str, color: str = "teal", palette=None, fill_alpha=None,
    height: float = 4.0, close: bool = True, legend_handles=None,
):
    """Vertical bar chart of counts (index = category), APA-sized, no in-image title."""
    import seaborn as sns

    fig, ax = new_figure(width=PAGE_WIDTH_IN, height=height)
    bar_style = {"palette": palette, "hue": counts.index, "legend": False} if palette else {"color": color}
    sns.barplot(x=counts.index, y=counts.values, ax=ax, **bar_style)
    fade_fill(ax.patches, **({"alpha": fill_alpha} if fill_alpha else {}))
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels([_wrap_two_lines(label) for label in counts.index], rotation=0, ha="center")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    apa_axes(ax)
    ax.grid(axis="x", visible=False)
    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper right", frameon=False)
    fig.tight_layout()
    save_apa_figure(fig, fig_name)
    if close:
        plt.close(fig)
    return fig


def _value_counts(responses: pd.DataFrame, column: str, order=None) -> pd.Series:
    counts = responses[column].value_counts()
    return counts.reindex(order).fillna(0).astype(int) if order else counts


def make_fig12_to_fig15() -> None:
    responses = data_cleaning.load_responses(RAW_PATH)
    experience_legend = [
        Patch(facecolor=to_rgba(GROUP_COLORS[g], FILL_ALPHA), edgecolor=GROUP_COLORS[g], linewidth=0.8, label=GROUP_LABELS[g])
        for g in GROUP_ORDER
    ]
    make_count_figure(
        _value_counts(responses, config.EXPERIENCE_COLUMN, EXPERIENCE_ORDER),
        "fig12_experience_distribution", "Years of professional experience", "Number of respondents",
        palette=EXPERIENCE_PALETTE, legend_handles=experience_legend,
    )
    make_count_figure(
        _value_counts(responses, DOMAIN_COLUMN),
        "fig13_development_domain", "Primary development domain", "Number of respondents",
        fill_alpha=DOMAIN_FILL_ALPHA,
    )
    make_count_figure(
        _value_counts(responses, DURATION_COLUMN, DURATION_ORDER),
        "fig14_ai_use_duration", "Length of professional AI coding assistant use", "Number of respondents",
        fill_alpha=DOMAIN_FILL_ALPHA,
    )
    assistants = responses[ASSISTANT_COLUMN].dropna().str.split(",").explode().str.strip().value_counts()
    make_count_figure(
        assistants, "fig15_ai_coding_assistants_used", "AI coding assistant", "Number of respondents",
        fill_alpha=DOMAIN_FILL_ALPHA, height=4.4,
    )


# ---------------------------------------------------------------------------
# fig16 / fig17 - mean per task with t-based 95% CI (full sample, tasks ordered high to low)
# ---------------------------------------------------------------------------


def make_task_means_ci_figure(
    data: pd.DataFrame, construct: str, fig_name: str, table_stem: str, scale_label: str
) -> None:
    table = pd.read_csv(TABLES_DIR / f"{table_stem}.csv")
    n_respondents = int(table["n"].max())
    if n_respondents != len(data):
        raise AssertionError(f"{fig_name}: expected every respondent ({len(data)}), got {n_respondents} answers")

    plot_task_means_ci(table, construct, scale_label, fig_name)


# ---------------------------------------------------------------------------
# fig18 / fig19 / fig20 - supplementary figures built from the saved tables
# (fig20 also uses the raw composite scores, as fig03-fig05 do)
# ---------------------------------------------------------------------------

def make_fig18() -> None:
    """Reliance and verification task means with 95% CI, both in reliance-mean order.

    Saved side by side (fig18) and as one figure per construct (fig18a, fig18b).
    """
    reliance = pd.read_csv(TABLES_DIR / "reliance_task_means_ci.csv").sort_values("mean", ascending=False)
    verification = pd.read_csv(TABLES_DIR / "verification_task_means_ci.csv").set_index("task")
    tasks = list(reliance["task"])
    verification = verification.loc[tasks]
    reliance = reliance.set_index("task").loc[tasks]

    y_positions = np.arange(len(tasks))[::-1]  # highest reliance mean at the top
    panels = (
        ("Reliance", reliance, ("1 = do not rely at all", "7 = rely completely"), "fig18a_task_profile_reliance"),
        ("Verification", verification, ("1 = never verify", "7 = always verify thoroughly"),
         "fig18b_task_profile_verification"),
    )

    def draw(ax, table, xlabel: str) -> None:
        ax.errorbar(
            table["mean"], y_positions,
            xerr=[table["mean"] - table["ci95_low"], table["ci95_high"] - table["mean"]],
            fmt="none", ecolor="black", capsize=4, elinewidth=1.4, zorder=2,
        )
        ax.scatter(table["mean"], y_positions, s=40, color="black", marker=GROUP_MARKER, zorder=3)
        ax.set_xlim(1, 7)
        ax.set_xticks(range(1, 8))
        ax.set_xlabel(xlabel)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(tasks)
        ax.set_ylim(-0.5, len(tasks) - 0.5)  # half a row of padding above and below
        apa_axes(ax)
        ax.grid(axis="y", visible=False)

    fig, axes = new_figure(width=PAGE_WIDTH_IN, height=2.4, ncols=2, sharey=True)
    for ax, (construct, table, (low, high), _) in zip(axes, panels):
        draw(ax, table, f"Mean {construct.lower()}\n({low},\n{high})")  # wrapped to fit the half-width panel
        ax.text(0.0, 1.02, construct, transform=ax.transAxes, ha="left", va="bottom", fontsize=LABEL_FONTSIZE)
    fig.tight_layout(w_pad=3.0)  # extra gap between the two panels
    save_apa_figure(fig, "fig18_task_profile_reliance_verification")
    plt.close(fig)

    for construct, table, (low, high), fig_name in panels:
        fig, ax = new_figure(width=PAGE_WIDTH_IN, height=2.4)
        draw(ax, table, f"Mean {construct.lower()} ({low}, {high})")
        fig.tight_layout()
        save_apa_figure(fig, fig_name)
        plt.close(fig)


def make_fig19(data: pd.DataFrame) -> None:
    """Group means with t-based 95% CI for reliance and verification.

    Saved side by side (fig19) and as one figure per construct (fig19a, fig19b).
    """
    from scipy import stats

    group_n = group_counts(data, "general_reliance")
    summary = pd.read_csv(TABLES_DIR / "reliance_verification_group_summary.csv", header=[0, 1], index_col=0)
    y_positions = np.arange(len(GROUP_ORDER))[::-1]  # junior at the top
    panels = (
        ("Reliance", "fig19a_group_means_ci_reliance"),
        ("Verification", "fig19b_group_means_ci_verification"),
    )

    def draw(ax, construct: str, anchor_separator: str, n_separator: str) -> None:
        for y, group in zip(y_positions, GROUP_ORDER):
            n = group_n[group]
            mean = float(summary.loc[group, (construct, "mean")])
            sd = float(summary.loc[group, (construct, "std")])
            half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
            ax.errorbar(
                [mean], [y], xerr=[[half], [half]], fmt="none", ecolor=GROUP_COLORS[group],
                capsize=4, elinewidth=1.4, zorder=2,
            )
            ax.scatter([mean], [y], s=40, color=GROUP_COLORS[group], marker=GROUP_MARKER, zorder=3)
        ax.set_xlim(1, 7)
        ax.set_xticks(range(1, 8))
        ax.set_xlabel(f"Mean general {construct.lower()}\n(1 = Strongly disagree,{anchor_separator}7 = Strongly agree)")
        ax.set_yticks(y_positions)
        ax.set_yticklabels([f"{GROUP_LABELS[g]}{n_separator}($n$ = {group_n[g]})" for g in GROUP_ORDER])
        ax.set_ylim(-0.7, len(GROUP_ORDER) - 0.3)  # vertical padding above and below
        apa_axes(ax)
        ax.grid(axis="y", visible=False)

    fig, axes = new_figure(width=PAGE_WIDTH_IN, height=2.8, ncols=2, sharex=True, sharey=True)
    for ax, (construct, _) in zip(axes, panels):
        draw(ax, construct, "\n", " ")  # wrapped to fit the half-width panel
        ax.text(0.0, 1.02, construct, transform=ax.transAxes, ha="left", va="bottom", fontsize=LABEL_FONTSIZE)
    fig.tight_layout(w_pad=3.0)
    save_apa_figure(fig, "fig19_group_means_ci")
    plt.close(fig)

    for construct, fig_name in panels:
        # half the page width, plus room for the y-axis group labels
        fig, ax = new_figure(width=PAGE_WIDTH_IN / 2 + 0.6, height=2.0)
        draw(ax, construct, " ", "\n")
        fig.tight_layout()
        save_apa_figure(fig, fig_name)
        plt.close(fig)


def _r(value: float) -> str:
    """Format a correlation APA-style: no leading zero, true minus sign."""
    text = f"{value:.2f}".replace("0.", ".", 1)
    return text.replace("-", "−")


def make_fig20(data: pd.DataFrame) -> None:
    """Reliance-verification scatter, one panel per group, with OLS line as a visual aid."""
    corr = pd.read_csv(EXPLORATORY_DIR / "reliance_verification_correlation_by_group.csv", index_col="experience_group")
    fig_name = "fig20_scatter_by_group"
    fig, axes = new_figure(width=PAGE_WIDTH_IN, height=3.2, ncols=3, sharex=True, sharey=True)

    for ax, group in zip(axes, GROUP_ORDER):
        subset = data.loc[data["experience_group"] == group, ["general_reliance", "general_verification"]].dropna()
        x = subset["general_reliance"].to_numpy()
        y = subset["general_verification"].to_numpy()
        n = len(x)
        row = corr.loc[group]
        ax.scatter(
            x + jitter(n, 0.06, zlib.crc32(f"{fig_name}-{group}-x".encode())),
            y + jitter(n, 0.06, zlib.crc32(f"{fig_name}-{group}-y".encode())),
            s=18, facecolor="none", edgecolor=GROUP_COLORS[group], marker=GROUP_MARKER,
            linewidth=0.9, alpha=POINT_ALPHA,
        )
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 50)
        ax.plot(x_line, slope * x_line + intercept, color=GROUP_COLORS[group], linewidth=1.6)
        ax.text(
            0.04, 0.04,
            f"$r$ = {_r(row['pearson_r'])}\n95% CI [{_r(row['pearson_ci95_low'])}, {_r(row['pearson_ci95_high'])}]\n"
            f"$n$ = {int(row['n'])}",
            transform=ax.transAxes, va="bottom", ha="left", fontsize=TICK_FONTSIZE,
        )
        ax.text(0.0, 1.02, GROUP_LABELS[group], transform=ax.transAxes, ha="left", va="bottom", fontsize=LABEL_FONTSIZE)
        ax.set_xlim(0.5, 7.5)
        ax.set_ylim(0.5, 7.5)
        ax.set_xticks(range(1, 8))
        ax.set_yticks(range(1, 8))
        ax.set_xlabel("Reliance (1–7)")
        apa_axes(ax)
    axes[0].set_ylabel("Verification (1–7)")

    fig.tight_layout()
    save_apa_figure(fig, fig_name, directory=EXPLORATORY_FIGURES_DIR)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Build everything
# ---------------------------------------------------------------------------


def build_all() -> None:
    set_apa_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()
    item_labels = build_item_labels()

    # fig01 / fig02 - composite distributions
    make_distribution_figure(data, "general_reliance", "fig01_reliance_distribution", RELIANCE_SCALE_LABEL)
    make_distribution_figure(data, "general_verification", "fig02_verification_distribution", VERIFICATION_SCALE_LABEL)

    # fig03 / fig04 / fig05 - reliance-verification scatter, one file per group (general-item means;
    # per-group r are exploratory, read from results/exploratory)
    all_respondents = pd.read_csv(EXPLORATORY_DIR / "reliance_verification_correlation_by_group.csv", index_col="experience_group")
    scatter_fig_names = {"junior": "fig03_scatter_junior", "middle": "fig04_scatter_middle", "senior": "fig05_scatter_senior"}
    for group in GROUP_ORDER:
        make_scatter_figure(data, group, scatter_fig_names[group], all_respondents.loc[group])

    make_fig06()
    make_item_profile_figure(data, item_labels, "Reliance", "fig07_reliance_item_profile")
    make_item_profile_figure(data, item_labels, "Verification", "fig08_verification_item_profile")
    make_fig09()
    make_fig10()
    make_fig11()
    make_fig12_to_fig15()

    # fig16 / fig17 - mean per task with 95% CI (full sample)
    make_task_means_ci_figure(
        data, "Reliance", "fig16_reliance_task_means_ci", "reliance_task_means_ci", "1 = do not rely at all, 7 = rely completely",
    )
    make_task_means_ci_figure(
        data, "Verification", "fig17_verification_task_means_ci", "verification_task_means_ci", "1 = never verify, 7 = always verify thoroughly",
    )
    # fig18 - fig20 - supplementary figures (read the saved tables written above)
    make_fig18()
    make_fig19(data)
    make_fig20(data)
    print(f"Wrote figures to {FIGURES_DIR}")
