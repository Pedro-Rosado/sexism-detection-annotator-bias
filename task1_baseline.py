"""
Task 1 - Baseline sexism classifier.

Text features (keyness-selected uni/bi/trigrams) + sentiment and emotion features,
four model families compared with 5-fold CV at tweet level, then evaluated once on
the dev set with bootstrap confidence intervals.
"""
import json

import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.data import load_splits
from src.evaluation import bootstrap_metrics, format_interval
from src.modelling import MODEL_CANDIDATES, best_configurations, cross_validate, fit_and_predict
from src.reporting import save_figure, save_table, section
from src.text import keyness_table

BASELINE_FEATURES = {"use_panel": False, "use_rules": False}


def explore(train) -> None:
    """Keyness and emotion profiles on the training set (descriptive only)."""
    section("Top 20 unigrams over-represented in sexist tweets (keyness, chi2)")
    keyness = keyness_table(list(train.tokens), train.y.to_numpy(), n=1, min_term_freq=config.MIN_TERM_FREQ)
    save_table(keyness.head(20), "task1_keyness_unigrams")

    # Mean emotion features by label
    emotion_means = train.emotions.join(train.y).groupby(config.TARGET_COL).mean().T
    emotion_means.columns = ["NO", "YES"]
    fig, ax = plt.subplots(figsize=(9, 4))
    emotion_means.drop(index="sentiment").plot.bar(ax=ax)
    ax.set_title("Mean emotion features by label (training tweets)")
    ax.set_ylabel("Mean value")
    save_figure(fig, "task1_emotions_by_label")

    # Correlation between the emotion features
    corr = train.emotions.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    fig.colorbar(image, ax=ax)
    ax.set_title("Correlation of emotion features")
    save_figure(fig, "task1_emotion_correlation")


def main() -> None:
    train, dev = load_splits()
    print(f"Train: {len(train.tweets)} tweets | Dev: {len(dev.tweets)} tweets | "
          f"share sexist (train): {train.y.mean():.1%}")
    explore(train)

    # --- Model selection by cross-validation (dev set is not used here) -------
    section("5-fold cross-validation on the training tweets")
    summary, oof = cross_validate(train, BASELINE_FEATURES, MODEL_CANDIDATES)
    best = best_configurations(summary, oof, train.y)
    save_table(best[["model", "params", "threshold", "cv_auc_mean", "cv_auc_std", "cv_f1", "cv_precision", "cv_recall",
                     "cv_accuracy"]],
               "task1_cv_results")

    # --- Fit every best configuration on all training tweets, evaluate on dev ---
    section("Dev set (120 tweets, majority label, CV-tuned thresholds) with 95% bootstrap intervals")
    dev_rows = []
    for _, row in best.iterrows():
        factory, param_grid = MODEL_CANDIDATES[row["model"]]
        params = param_grid[row["param_id"]]
        _, _, _, (dev_proba,) = fit_and_predict(train, [dev], BASELINE_FEATURES, factory, params)
        metrics = bootstrap_metrics(dev.y, dev_proba, threshold=row["threshold"])
        dev_rows.append({"model": row["model"], "threshold": row["threshold"],
                         **{m: format_interval(metrics, m) for m in metrics.index}})
    save_table(pd.DataFrame(dev_rows), "task1_dev_results")

    # The baseline is the model with the best CV AUC (chosen without looking at dev)
    chosen = best.iloc[0]
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (config.OUTPUT_DIR / "task1_best_model.json").write_text(
        json.dumps({"model": chosen["model"], "param_id": int(chosen["param_id"]), "threshold": chosen["threshold"]})
    )
    print(f"\nBaseline model (best CV AUC): {chosen['model']} {chosen['params']}")


if __name__ == "__main__":
    main()
