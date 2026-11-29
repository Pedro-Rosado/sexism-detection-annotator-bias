"""
Task 6 - Do the annotator insights improve the baseline classifier?

The baseline model of task 1 (same algorithm and hyperparameters) is trained on
four feature sets, with the same CV folds:
    baseline         text + emotions
    + panel          + who annotated the tweet (tasks 2 and 3)
    + rules          + share of the panel matching association rules (task 4)
    + panel + rules  everything
Every label-dependent step is refitted inside each fold. A fifth run reproduces the
original design (rules mined once on all training tweets) to show the leakage.
The final comparison on dev uses a paired bootstrap over the same 120 tweets.

Task 5 (collaborative filtering) is not included: it needs the annotators' own
history, and 50 of the 54 dev/test annotators never appear in training.
"""
import json

import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.data import load_splits
from src.evaluation import (best_threshold, bootstrap_metrics, compute_metrics, format_difference,
                            format_interval, paired_bootstrap_difference)
from src.modelling import MODEL_CANDIDATES, cross_validate, fit_and_predict
from src.reporting import save_figure, save_table, section
from src.rules import RuleFeatures

FEATURE_SETS = {
    "baseline": {"use_panel": False, "use_rules": False},
    "+ panel": {"use_panel": True, "use_rules": False},
    "+ rules": {"use_panel": False, "use_rules": True},
    "+ panel + rules": {"use_panel": True, "use_rules": True},
}


def baseline_model() -> tuple:
    """Model family and hyperparameters chosen in task 1 (XGBoost default if task 1 was not run)."""
    path = config.OUTPUT_DIR / "task1_best_model.json"
    choice = json.loads(path.read_text()) if path.exists() else {"model": "xgboost", "param_id": 0}
    factory, param_grid = MODEL_CANDIDATES[choice["model"]]
    return choice["model"], factory, param_grid[choice["param_id"]]


def main() -> None:
    train, dev = load_splits()
    model_name, factory, params = baseline_model()
    candidates = {model_name: (factory, [params])}
    print(f"Model: {model_name} {params}")

    # --- Cross-validated comparison of the feature sets ------------------
    section("5-fold CV on training tweets (same folds for every feature set)")
    cv_rows, thresholds = [], {}
    for name, kwargs in FEATURE_SETS.items():
        print(f"{name}:")
        summary, oof = cross_validate(train, kwargs, candidates)
        thresholds[name] = best_threshold(train.y, oof[(model_name, 0)])
        oof_metrics = compute_metrics(train.y, oof[(model_name, 0)], thresholds[name])
        cv_rows.append({"features": name, "threshold": thresholds[name], "cv_auc_mean": summary["cv_auc_mean"].iloc[0],
                        "cv_auc_std": summary["cv_auc_std"].iloc[0], "cv_f1": oof_metrics["f1"]})

    # Original design: rules mined once on all training tweets, then used inside CV
    print("original design (leaky rules):")
    leaky_rules = RuleFeatures().fit(train.annotations, train.tokens)
    summary, oof = cross_validate(train, {"use_panel": True, "fixed_rules": leaky_rules}, candidates)
    cv_rows.append({"features": "+ panel + rules, mined on all train (original, leaky)",
                    "cv_auc_mean": summary["cv_auc_mean"].iloc[0], "cv_auc_std": summary["cv_auc_std"].iloc[0],
                    "cv_f1": compute_metrics(train.y, oof[(model_name, 0)], thresholds["+ panel + rules"])["f1"]})
    save_table(pd.DataFrame(cv_rows), "task6_cv_feature_sets")
    (config.OUTPUT_DIR / "task6_thresholds.json").write_text(json.dumps(thresholds))

    # --- Fit on all training tweets and evaluate once on dev ------------------
    section("Dev set: each feature set vs the baseline (paired bootstrap)")
    dev_proba = {}
    for name, kwargs in FEATURE_SETS.items():
        builder, model, X_train, (proba,) = fit_and_predict(train, [dev], kwargs, factory, params)
        dev_proba[name] = proba
        if name == "+ panel + rules" and hasattr(model, "feature_importances_"):
            importance = pd.Series(model.feature_importances_, index=X_train.columns).sort_values()
            fig, ax = plt.subplots(figsize=(7, 10))
            importance.tail(25).plot.barh(ax=ax)
            ax.set_title("Feature importance, full model (top 25)")
            save_figure(fig, "task6_feature_importance")

    dev_rows = []
    for name, proba in dev_proba.items():
        metrics = bootstrap_metrics(dev.y, proba, threshold=thresholds[name])
        row = {"features": name, "auc": format_interval(metrics, "auc"), "f1": format_interval(metrics, "f1")}
        if name != "baseline":
            diff = paired_bootstrap_difference(dev.y, dev_proba["baseline"], proba,
                                               thresholds["baseline"], thresholds[name])
            row["delta_auc"] = format_difference(diff, "auc")
            row["delta_f1"] = format_difference(diff, "f1")
        dev_rows.append(row)
    save_table(pd.DataFrame(dev_rows).fillna("-"), "task6_dev_comparison")


if __name__ == "__main__":
    main()
