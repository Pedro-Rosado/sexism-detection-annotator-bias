"""
Extension 2 - Learning from annotator disagreement with soft labels.

The majority vote turns 3-3 and 4-2 tweets into the same "YES" as 6-0 tweets. Here
each tweet's target is the share of annotators who said YES, and two questions are
asked for the two strongest representations (TF-IDF and sentence embeddings):
  1. Does soft training hurt the usual hard-label metrics (AUC, F1 vs majority)?
  2. Does it predict the level of disagreement better (cross-entropy against the
     YES share, correlation with it)?
"""
import json

import numpy as np
import pandas as pd

from src import config
from src.data import load_splits
from src.evaluation import best_threshold, bootstrap_metrics, format_interval
from src.reporting import save_table, section
from src.textmodels import TextLogit, cv_text_model, embed_tweets

EPS = 1e-6


def soft_metrics(yes_share, proba) -> dict:
    """How well the probability matches the share of YES votes."""
    p = np.clip(np.asarray(proba), EPS, 1 - EPS)
    q = np.asarray(yes_share)
    return {
        "soft_cross_entropy": float(np.mean(-(q * np.log(p) + (1 - q) * np.log(1 - p)))),
        "mae_vs_share": float(np.mean(np.abs(p - q))),
        "pearson_vs_share": float(np.corrcoef(p, q)[0, 1]),
    }


def paired_soft_difference(yes_share, proba_hard, proba_soft, n_boot: int = config.N_BOOTSTRAP) -> str:
    """Soft minus hard cross-entropy on the same resampled tweets (negative = soft is better)."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    q, a, b = map(np.asarray, (yes_share, proba_hard, proba_soft))
    point = soft_metrics(q, b)["soft_cross_entropy"] - soft_metrics(q, a)["soft_cross_entropy"]
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(q), len(q))
        diffs.append(soft_metrics(q[idx], b[idx])["soft_cross_entropy"] - soft_metrics(q[idx], a[idx])["soft_cross_entropy"])
    low, high = np.quantile(diffs, [0.025, 0.975])
    return f"{point:+.3f} [{low:+.3f}, {high:+.3f}]"


def main() -> None:
    train, dev = load_splits()
    embeddings = pd.concat([embed_tweets(train, "train"), embed_tweets(dev, "dev")])
    representations = {
        "TF-IDF": lambda C, soft: TextLogit("tfidf", C, soft=soft),
        "sentence embeddings": lambda C, soft: TextLogit("embeddings", C, soft=soft, embeddings=embeddings),
    }

    cv_rows, dev_rows, dev_proba = [], [], {}
    for rep_name, make in representations.items():
        for soft in (False, True):
            label = f"{rep_name}, {'soft' if soft else 'hard'} labels"
            print(f"{label}...")
            best_C, (auc_mean, auc_std, oof) = cv_text_model(train, lambda C: make(C, soft))
            threshold = best_threshold(train.y, oof)
            cv_rows.append({"model": label, "C": best_C, "threshold": threshold, "cv_auc_mean": auc_mean,
                            "cv_auc_std": auc_std, **soft_metrics(train.tweets["yes_share"], oof)})

            proba = make(best_C, soft).fit(train).predict_proba(dev)
            dev_proba[label] = proba
            metrics = bootstrap_metrics(dev.y, proba, threshold=threshold)
            dev_rows.append({"model": label, "auc": format_interval(metrics, "auc"),
                             "f1": format_interval(metrics, "f1"),
                             **{k: round(v, 3) for k, v in soft_metrics(dev.tweets["yes_share"], proba).items()}})

    section("5-fold CV on training tweets (hard metrics vs majority, soft metrics vs YES share)")
    cv_table = pd.DataFrame(cv_rows)
    save_table(cv_table, "ext2_cv_results")

    # Final model for the test predictions: best CV AUC among these four (chosen without dev)
    final = cv_table.loc[cv_table["cv_auc_mean"].idxmax()]
    (config.OUTPUT_DIR / "final_model.json").write_text(json.dumps({
        "model": final["model"], "C": float(final["C"]), "threshold": float(final["threshold"]),
    }))
    print(f"\nFinal model (best CV AUC): {final['model']}")

    section("Dev set (120 tweets)")
    save_table(pd.DataFrame(dev_rows), "ext2_dev_results")

    section("Soft minus hard training: cross-entropy against the YES share on dev (paired bootstrap)")
    for rep_name in representations:
        hard, soft = dev_proba[f"{rep_name}, hard labels"], dev_proba[f"{rep_name}, soft labels"]
        print(f"{rep_name}: {paired_soft_difference(dev.tweets['yes_share'], hard, soft)}")

    # Where does disagreement live? Predicted probability by observed YES share (dev)
    best = dev_proba["sentence embeddings, soft labels"]
    by_share = pd.DataFrame({"yes_share": dev.tweets["yes_share"].round(2), "predicted": best})
    section("Sentence embeddings, soft labels: mean prediction by observed YES share (dev)")
    save_table(by_share.groupby("yes_share")["predicted"].agg(["size", "mean"]).reset_index(), "ext2_calibration_by_share")


if __name__ == "__main__":
    main()
