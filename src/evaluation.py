"""Metrics at tweet level, with bootstrap confidence intervals."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src import config

METRIC_NAMES = ["auc", "f1", "precision", "recall", "accuracy"]


def compute_metrics(y_true, proba, threshold: float = config.DECISION_THRESHOLD) -> dict:
    """AUC on the probabilities; the other metrics at the decision threshold, YES = positive."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "auc": roc_auc_score(y_true, proba),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
    }


def best_threshold(y_true, proba) -> float:
    """
    Decision threshold that maximizes F1. Chosen on out-of-fold CV predictions, never
    on the dev set; 0.5 left the recall of the baseline at about 0.58.
    """
    candidates = np.round(np.arange(0.20, 0.81, 0.01), 2)
    scores = [f1_score(y_true, (np.asarray(proba) >= t).astype(int), zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def bootstrap_metrics(y_true, proba, threshold: float = config.DECISION_THRESHOLD,
                      n_boot: int = config.N_BOOTSTRAP, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Point estimate and 95% percentile interval of each metric (tweets resampled)."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():  # AUC needs both classes
            continue
        samples.append(compute_metrics(y_true[idx], proba[idx], threshold))
    samples = pd.DataFrame(samples)
    point = compute_metrics(y_true, proba, threshold)
    return pd.DataFrame(
        {
            "estimate": point,
            "ci_low": samples.quantile(0.025),
            "ci_high": samples.quantile(0.975),
        }
    ).loc[METRIC_NAMES]


def paired_bootstrap_difference(y_true, proba_a, proba_b, threshold_a: float = config.DECISION_THRESHOLD,
                                threshold_b: float = config.DECISION_THRESHOLD, n_boot: int = config.N_BOOTSTRAP,
                                seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """
    Difference (B - A) in each metric on the same resampled tweets, with a 95% interval
    and the share of resamples where B is not better (a one-sided bootstrap p-value).
    """
    y_true, proba_a, proba_b = map(np.asarray, (y_true, proba_a, proba_b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        a = compute_metrics(y_true[idx], proba_a[idx], threshold_a)
        b = compute_metrics(y_true[idx], proba_b[idx], threshold_b)
        diffs.append({m: b[m] - a[m] for m in METRIC_NAMES})
    diffs = pd.DataFrame(diffs)
    point_a = compute_metrics(y_true, proba_a, threshold_a)
    point_b = compute_metrics(y_true, proba_b, threshold_b)
    return pd.DataFrame(
        {
            "difference": {m: point_b[m] - point_a[m] for m in METRIC_NAMES},
            "ci_low": diffs.quantile(0.025),
            "ci_high": diffs.quantile(0.975),
            "p_not_better": (diffs <= 0).mean(),
        }
    ).loc[METRIC_NAMES]


def format_interval(metrics: pd.DataFrame, metric: str) -> str:
    """'0.806 [0.713, 0.888]' from a bootstrap_metrics table."""
    row = metrics.loc[metric]
    return f"{row['estimate']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"


def format_difference(diff: pd.DataFrame, metric: str) -> str:
    """'+0.015 [-0.027, +0.062]' from a paired_bootstrap_difference table."""
    row = diff.loc[metric]
    return f"{row['difference']:+.3f} [{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]"
