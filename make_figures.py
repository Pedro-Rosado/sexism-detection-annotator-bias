"""
Figures for the README, written to docs/figures/ (tracked by git, unlike outputs/).
Run after the tasks and extensions, since it reads their result tables.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.annotators import annotator_behaviour, annotator_demographics
from src.data import load_annotations

FIGURE_DIR = config.ROOT_DIR / "docs" / "figures"

# Palette: two categorical slots validated for colour-blind separation, plus text inks
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_MUTED, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": TEXT_MUTED, "ytick.color": TEXT_MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def save(fig, name: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def model_comparison() -> None:
    """Dev AUC (95% CI) and CV AUC of the hand-picked features vs standard text models."""
    df = pd.read_csv(config.OUTPUT_DIR / "ext1_dev_auc_numeric.csv").iloc[::-1]
    labels = ["Hand-picked features\n(XGBoost)", "TF-IDF uni+bigrams\n(logistic)", "Sentence embeddings\n(logistic)"][::-1]
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.errorbar(df["auc_estimate"], y, xerr=[df["auc_estimate"] - df["auc_ci_low"], df["auc_ci_high"] - df["auc_estimate"]],
                fmt="o", color=BLUE, ecolor=BLUE, elinewidth=2, capsize=0, markersize=8, label="Dev AUC (95% CI)")
    ax.scatter(df["cv_auc_mean"], y + 0.22, marker="D", s=40, color=ORANGE, edgecolor="white", linewidth=1.5,
               zorder=3, label="5-fold CV AUC")
    for yi, (dev, cv) in enumerate(zip(df["auc_estimate"], df["cv_auc_mean"])):
        ax.annotate(f"{dev:.2f}", (dev, yi), xytext=(0, -14), textcoords="offset points", ha="center", color=TEXT, fontsize=9)
    ax.set_yticks(y, labels)
    ax.set_xlim(0.65, 1.0)
    ax.set_ylim(-0.6, len(df) - 0.4)
    ax.set_xlabel("ROC AUC")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
    ax.set_title("Standard text representations beat the hand-picked features", pad=28)
    save(fig, "model_comparison")


def leniency_by_age() -> None:
    """Mean annotator leniency by age group with 95% CI (one point per annotator)."""
    annotations = load_annotations(config.TRAIN_FILE)
    annotators = annotator_behaviour(annotations).join(annotator_demographics(annotations))
    stats = annotators.groupby("age")["leniency"].agg(["mean", "sem", "size"]).loc[["18-22", "23-45", "46+"]]

    fig, ax = plt.subplots(figsize=(6, 3))
    y = np.arange(len(stats))
    ax.barh(y, stats["mean"], height=0.5, color=BLUE, xerr=1.96 * stats["sem"], ecolor=TEXT_MUTED,
            error_kw={"elinewidth": 1.2})
    ax.axvline(0, color=TEXT_MUTED, linewidth=1)
    ax.set_yticks(y, [f"{age} (n={n})" for age, n in zip(stats.index, stats["size"])])
    ax.set_xlabel("Leniency: own label minus co-annotators' mean on the same tweets")
    ax.grid(axis="y", visible=False)
    ax.set_title("The youngest annotators flag sexism less often")
    save(fig, "leniency_by_age")


def annotator_clusters() -> None:
    """Behavioural clusters of annotators (task 3)."""
    df = pd.read_csv(config.OUTPUT_DIR / "task3_annotator_clusters.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for cluster, color, name in [(0, BLUE, "Strict"), (1, ORANGE, "Lenient")]:
        part = df[df["cluster"] == cluster]
        ax.scatter(part["yes_rate"], part["agreement"], s=22, color=color, edgecolor="white", linewidth=0.8,
                   label=f"{name} (n={len(part)})")
        ax.annotate(name, (part["yes_rate"].median(), 1.06), color=TEXT, ha="center", fontweight="bold")
    ax.set_ylim(top=1.1)
    ax.set_xlabel("Share of tweets labelled sexist")
    ax.set_ylabel("Agreement with co-annotators' majority")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.set_title("Two stable labelling profiles among the 348 annotators")
    save(fig, "annotator_clusters")


def prediction_vs_disagreement() -> None:
    """Mean predicted probability by observed share of YES votes (dev, soft-label model)."""
    df = pd.read_csv(config.OUTPUT_DIR / "ext2_calibration_by_share.csv")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot([0, 1], [0, 1], color=TEXT_MUTED, linewidth=1, linestyle="--")
    ax.annotate("perfect match", (0.78, 0.84), color=TEXT_MUTED, fontsize=9, rotation=35)
    ax.plot(df["yes_share"], df["mean"], color=BLUE, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=1.5)
    for share, mean, n in zip(df["yes_share"], df["mean"], df["size"]):
        ax.annotate(f"n={n}", (share, mean), xytext=(0, 9), textcoords="offset points", ha="center",
                    color=TEXT_MUTED, fontsize=8)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Share of the 6 annotators who said YES")
    ax.set_ylabel("Mean predicted probability")
    ax.set_title("Predictions follow disagreement, but compressed")
    save(fig, "prediction_vs_disagreement")


def main() -> None:
    model_comparison()
    leniency_by_age()
    annotator_clusters()
    prediction_vs_disagreement()
    print(f"Figures saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
