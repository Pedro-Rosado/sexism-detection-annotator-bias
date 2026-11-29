"""
Extension 1 - How good is the hand-picked feature set?

Compares the task 1 baseline (32 keyness n-grams + emotion features) with two
standard text representations, each with a regularized logistic regression:
  - TF-IDF over all unigrams and bigrams of the clean tokens
  - sentence embeddings of the raw tweet (all-mpnet-base-v2, not fine-tuned)
Same CV folds, thresholds tuned on out-of-fold predictions, one evaluation on dev
with a paired bootstrap against the baseline.
"""
import json

import pandas as pd

from src import config
from src.data import load_splits
from src.evaluation import (best_threshold, bootstrap_metrics, compute_metrics, format_difference, format_interval,
                            paired_bootstrap_difference)
from src.modelling import MODEL_CANDIDATES, cross_validate, fit_and_predict
from src.reporting import save_table, section
from src.textmodels import TextLogit, cv_text_model, embed_tweets

BASELINE_FEATURES = {"use_panel": False, "use_rules": False}


def hand_picked_baseline(train, dev) -> dict:
    """CV and dev predictions of the task 1 model (XGBoost default if task 1 was not run)."""
    path = config.OUTPUT_DIR / "task1_best_model.json"
    choice = json.loads(path.read_text()) if path.exists() else {"model": "xgboost", "param_id": 0}
    factory, param_grid = MODEL_CANDIDATES[choice["model"]]
    params = param_grid[choice["param_id"]]

    summary, oof = cross_validate(train, BASELINE_FEATURES, {choice["model"]: (factory, [params])})
    oof = oof[(choice["model"], 0)]
    _, _, _, (dev_proba,) = fit_and_predict(train, [dev], BASELINE_FEATURES, factory, params)
    return {"name": f"hand-picked features ({choice['model']})", "setting": str(params),
            "cv_auc_mean": summary["cv_auc_mean"].iloc[0], "cv_auc_std": summary["cv_auc_std"].iloc[0],
            "oof": oof, "dev_proba": dev_proba}


def text_model(train, dev, name: str, make_model) -> dict:
    """Tune C by CV, then fit on all training tweets and predict dev."""
    best_C, (auc_mean, auc_std, oof) = cv_text_model(train, make_model)
    dev_proba = make_model(best_C).fit(train).predict_proba(dev)
    return {"name": name, "setting": f"C={best_C}", "cv_auc_mean": auc_mean, "cv_auc_std": auc_std,
            "oof": oof, "dev_proba": dev_proba}


def main() -> None:
    train, dev = load_splits()

    print("Hand-picked baseline...")
    results = [hand_picked_baseline(train, dev)]

    print("TF-IDF + logistic regression...")
    results.append(text_model(train, dev, "TF-IDF uni+bigrams + logistic", lambda C: TextLogit("tfidf", C)))

    print("Sentence embeddings + logistic regression...")
    embeddings = pd.concat([embed_tweets(train, "train"), embed_tweets(dev, "dev")])
    results.append(text_model(train, dev, "sentence embeddings + logistic",
                              lambda C: TextLogit("embeddings", C, embeddings=embeddings)))

    # --- Cross-validation ---------------------------------------------------
    section("5-fold CV on training tweets")
    for result in results:
        result["threshold"] = best_threshold(train.y, result["oof"])
    save_table(pd.DataFrame([{
        "model": r["name"], "setting": r["setting"], "threshold": r["threshold"],
        "cv_auc_mean": r["cv_auc_mean"], "cv_auc_std": r["cv_auc_std"],
        "cv_f1": compute_metrics(train.y, r["oof"], r["threshold"])["f1"],
    } for r in results]), "ext1_cv_results")

    # --- Dev, against the hand-picked baseline -----------------------------
    section("Dev set (120 tweets) vs the hand-picked baseline (paired bootstrap)")
    base = results[0]
    rows, numeric = [], []
    for r in results:
        metrics = bootstrap_metrics(dev.y, r["dev_proba"], threshold=r["threshold"])
        row = {"model": r["name"], "auc": format_interval(metrics, "auc"), "f1": format_interval(metrics, "f1")}
        if r is not base:
            diff = paired_bootstrap_difference(dev.y, base["dev_proba"], r["dev_proba"], base["threshold"], r["threshold"])
            row["delta_auc"] = format_difference(diff, "auc")
            row["delta_f1"] = format_difference(diff, "f1")
        rows.append(row)
        numeric.append({"model": r["name"], **{f"auc_{k}": metrics.loc["auc", k] for k in metrics.columns},
                        "cv_auc_mean": r["cv_auc_mean"]})
    save_table(pd.DataFrame(rows).fillna("-"), "ext1_dev_results")
    pd.DataFrame(numeric).to_csv(config.OUTPUT_DIR / "ext1_dev_auc_numeric.csv", index=False)


if __name__ == "__main__":
    main()
