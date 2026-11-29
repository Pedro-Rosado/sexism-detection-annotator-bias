"""
Task 2 - Do annotator demographics relate to how often they label tweets as sexist?

The 19,560 annotations are not independent: each annotator contributes ~57 labels
and each tweet gets 6. Two analyses respect that structure:
  1. Annotator level: one leniency score per annotator (own label minus the mean of
     the co-annotators on the same tweets), compared across demographic groups with
     Kruskal-Wallis tests.
  2. A multivariable model of that leniency on all demographics together, still with
     one row per annotator, so each effect is adjusted for the others and the
     uncertainty reflects the number of annotators, not the number of rows.
The naive row-level chi-squared test of the original code is kept for comparison.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src import config
from src.annotators import annotator_behaviour, annotator_demographics, group_rare_levels
from src.data import load_annotations
from src.reporting import save_figure, save_table, section


def naive_chi_squared(annotations: pd.DataFrame) -> pd.DataFrame:
    """Row-level chi-squared tests (treat every annotation as independent - optimistic)."""
    rows = []
    for col in config.DEMOGRAPHIC_COLS:
        chi2, p_value, dof, _ = stats.chi2_contingency(pd.crosstab(annotations[col], annotations[config.TARGET_COL]))
        rows.append({"variable": col, "chi2": chi2, "df": dof, "p_value": p_value})
    return pd.DataFrame(rows)


def annotator_level_tests(annotators: pd.DataFrame) -> pd.DataFrame:
    """Kruskal-Wallis on leniency across groups, with epsilon-squared as effect size."""
    rows = []
    n = len(annotators)
    for col in config.DEMOGRAPHIC_COLS:
        groups = [g["leniency"].to_numpy() for _, g in annotators.groupby(col) if len(g) >= 2]
        h_stat, p_value = stats.kruskal(*groups)
        rows.append({
            "variable": col,
            "n_groups": len(groups),
            "H": h_stat,
            "p_value": p_value,
            "epsilon_sq": (h_stat - len(groups) + 1) / (n - len(groups)),
        })
    return pd.DataFrame(rows)


def plot_leniency(annotators: pd.DataFrame) -> None:
    """Mean leniency (with 95% CI) per demographic group."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, col in zip(axes.ravel(), config.DEMOGRAPHIC_COLS):
        stats_by_group = annotators.groupby(col)["leniency"].agg(["mean", "sem", "size"]).sort_values("mean")
        labels = [f"{level} (n={size})" for level, size in zip(stats_by_group.index, stats_by_group["size"])]
        ax.barh(labels, stats_by_group["mean"], xerr=1.96 * stats_by_group["sem"].fillna(0), color="#4C72B0")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"Leniency by {col}")
        ax.set_xlabel("Own label minus co-annotators' mean (95% CI)")
    axes.ravel()[-1].axis("off")
    fig.tight_layout()
    save_figure(fig, "task2_leniency_by_demographics")


def multivariable_model(annotators: pd.DataFrame) -> pd.DataFrame:
    """
    Annotator-level linear model: leniency ~ all demographics together, weighted by
    the number of labels and with robust (HC3) standard errors. Each annotator counts
    once, and every effect is adjusted for the other demographics.
    """
    exog = pd.get_dummies(annotators[config.DEMOGRAPHIC_COLS], drop_first=True, dtype=float)
    exog = sm.add_constant(exog)
    result = sm.WLS(annotators["leniency"], exog, weights=annotators["n_labels"]).fit(cov_type="HC3")

    effects = pd.DataFrame({
        "term": result.params.index,
        "effect": result.params.to_numpy(),  # change in leniency vs the reference level
        "ci_low": result.conf_int()[0].to_numpy(),
        "ci_high": result.conf_int()[1].to_numpy(),
        "p_value": result.pvalues.to_numpy(),
    })
    print(f"R-squared: {result.rsquared:.3f} | joint F-test p-value: {result.f_pvalue:.4f}")
    return effects[effects["term"] != "const"].sort_values("p_value").reset_index(drop=True)


def main() -> None:
    annotations = load_annotations(config.TRAIN_FILE)
    demographics = group_rare_levels(annotator_demographics(annotations))
    annotators = annotator_behaviour(annotations).join(demographics)
    print(f"{len(annotations)} annotations by {len(annotators)} annotators on "
          f"{annotations[config.ID_COL].nunique()} tweets")

    section("Naive row-level chi-squared (annotations treated as independent)")
    save_table(naive_chi_squared(annotations.assign(**{c: annotations[config.ANNOTATOR_COL].map(demographics[c])
                                                        for c in ["country", "ethnicity"]})),
               "task2_naive_chi_squared")

    section("Annotator-level Kruskal-Wallis on leniency")
    save_table(annotator_level_tests(annotators), "task2_annotator_level_tests")
    plot_leniency(annotators)

    section("Annotator-level multivariable model of leniency (all demographics together)")
    save_table(multivariable_model(annotators), "task2_multivariable_effects")


if __name__ == "__main__":
    main()
