"""Candidate models, tweet-level cross-validation and final fits."""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src import config
from src.data import ExistData
from src.evaluation import best_threshold, compute_metrics
from src.features import TweetFeatureBuilder


# ---------------------------------------------------------------
# Candidate models (same four families as the original caret code)
# ---------------------------------------------------------------
def make_logistic(params: dict):
    # Unpenalized (C = infinity), like glm(family = binomial); scaling only helps the solver converge
    return make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=5000))


def make_svm(params: dict):
    # Platt-scaled probabilities (needed for AUC), calibrated with internal 5-fold CV
    return make_pipeline(
        StandardScaler(),
        CalibratedClassifierCV(SVC(kernel="linear", C=params["C"]), method="sigmoid", cv=5, ensemble=False),
    )


def make_xgboost(params: dict):
    return XGBClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=config.RANDOM_STATE,
        n_jobs=4,
    )


def make_random_forest(params: dict):
    return RandomForestClassifier(
        n_estimators=500,
        max_features=params["max_features"],
        min_samples_leaf=params["min_samples_leaf"],
        random_state=config.RANDOM_STATE,
        n_jobs=4,
    )


def grid(**values) -> list:
    """All combinations of the given hyperparameter values."""
    keys = list(values)
    return [dict(zip(keys, combo)) for combo in product(*values.values())]


MODEL_CANDIDATES = {
    "logistic_regression": (make_logistic, [{}]),
    "svm_linear": (make_svm, grid(C=[0.1, 1.0])),
    "xgboost": (make_xgboost, grid(n_estimators=[200, 400], max_depth=[2, 4], learning_rate=[0.05, 0.1])),
    "random_forest": (make_random_forest, grid(max_features=["sqrt", 0.5], min_samples_leaf=[1, 5])),
}


# ---------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------
def cross_validate(data: ExistData, builder_kwargs: dict, candidates: dict) -> tuple:
    """
    Stratified K-fold CV over tweets. The feature builder (n-gram selection, clusters,
    rules) is refitted inside every fold, then every candidate model and
    hyperparameter set is trained on the same fold features.

    Returns a summary table (mean/std AUC per configuration) and the out-of-fold
    probabilities of each configuration.
    """
    folds = StratifiedKFold(config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    tweet_ids = data.tweets.index
    oof = {}
    fold_rows = []

    for fold, (train_idx, val_idx) in enumerate(folds.split(data.tweets, data.y)):
        train_part, val_part = data.subset(tweet_ids[train_idx]), data.subset(tweet_ids[val_idx])
        builder = TweetFeatureBuilder(**builder_kwargs)
        X_train, X_val = builder.fit_transform(train_part), builder.transform(val_part)

        for model_name, (factory, param_grid) in candidates.items():
            for param_id, params in enumerate(param_grid):
                model = factory(params).fit(X_train, train_part.y)
                proba = model.predict_proba(X_val)[:, 1]

                key = (model_name, param_id)
                oof.setdefault(key, pd.Series(np.nan, index=tweet_ids))
                oof[key].loc[val_part.tweets.index] = proba
                fold_rows.append({"model": model_name, "param_id": param_id, "fold": fold,
                                  "auc": roc_auc_score(val_part.y, proba)})
        print(f"  fold {fold + 1}/{config.N_FOLDS} done")

    summary = (
        pd.DataFrame(fold_rows)
        .groupby(["model", "param_id"])["auc"]
        .agg(cv_auc_mean="mean", cv_auc_std="std")
        .reset_index()
    )
    summary["params"] = [str(candidates[m][1][p]) for m, p in zip(summary["model"], summary["param_id"])]
    return summary, oof


def best_configurations(summary: pd.DataFrame, oof: dict, y: pd.Series) -> pd.DataFrame:
    """Best hyperparameters per model (by mean CV AUC) with their out-of-fold metrics."""
    best = summary.loc[summary.groupby("model")["cv_auc_mean"].idxmax()].copy()
    best["threshold"] = [best_threshold(y, oof[(m, p)]) for m, p in zip(best["model"], best["param_id"])]
    oof_metrics = [compute_metrics(y, oof[(m, p)], t) for m, p, t in zip(best["model"], best["param_id"], best["threshold"])]
    for metric in ["f1", "precision", "recall", "accuracy"]:
        best[f"cv_{metric}"] = [row[metric] for row in oof_metrics]
    return best.sort_values("cv_auc_mean", ascending=False).reset_index(drop=True)


def fit_and_predict(train: ExistData, others: list, builder_kwargs: dict, factory, params: dict) -> tuple:
    """Fit features and model on the full training split; return probabilities for each other split."""
    builder = TweetFeatureBuilder(**builder_kwargs)
    X_train = builder.fit_transform(train)
    model = factory(params).fit(X_train, train.y)
    probas = [model.predict_proba(builder.transform(split))[:, 1] for split in others]
    return builder, model, X_train, probas
