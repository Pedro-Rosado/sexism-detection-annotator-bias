"""Annotator behaviour, behaviour-based clusters and panel-composition features."""
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

BEHAVIOUR_COLS = ["yes_rate", "leniency", "agreement"]


# ---------------------------------------------------------------
# Annotator-level tables
# ---------------------------------------------------------------
def annotator_demographics(annotations: pd.DataFrame) -> pd.DataFrame:
    """One row per annotator with their demographic attributes."""
    return annotations.groupby(config.ANNOTATOR_COL)[config.DEMOGRAPHIC_COLS].first()


def group_rare_levels(demographics: pd.DataFrame, min_count: int = config.MIN_ANNOTATORS_PER_LEVEL) -> pd.DataFrame:
    """Group countries/ethnicities with fewer than `min_count` annotators as "Other"."""
    grouped = demographics.copy()
    for col in ["country", "ethnicity"]:
        counts = grouped[col].value_counts()
        rare = counts[counts < min_count].index
        grouped.loc[grouped[col].isin(rare), col] = "Other"
    return grouped


def annotator_behaviour(annotations: pd.DataFrame) -> pd.DataFrame:
    """
    How each annotator labels, compared with the rest of the panel on the same tweets:
      - yes_rate:  share of their labels that are YES
      - leniency:  mean of (own label - mean label of the other annotators of the tweet);
                   > 0 means they flag sexism more often than their co-annotators
      - agreement: share of tweets where they agree with the majority of the others
    Comparing with co-annotators removes the effect of which tweets each person saw.
    """
    df = annotations[[config.ID_COL, config.ANNOTATOR_COL, config.TARGET_COL]].copy()
    tweet_sum = df.groupby(config.ID_COL)[config.TARGET_COL].transform("sum")
    tweet_n = df.groupby(config.ID_COL)[config.TARGET_COL].transform("size")

    # Mean label of the *other* annotators of the same tweet
    df = df[tweet_n > 1].copy()
    others_mean = (tweet_sum[df.index] - df[config.TARGET_COL]) / (tweet_n[df.index] - 1)
    df["deviation"] = df[config.TARGET_COL] - others_mean
    df["agrees"] = (df[config.TARGET_COL] == (others_mean >= 0.5).astype(int)).astype(int)

    behaviour = df.groupby(config.ANNOTATOR_COL).agg(
        n_labels=(config.TARGET_COL, "size"),
        yes_rate=(config.TARGET_COL, "mean"),
        leniency=("deviation", "mean"),
        agreement=("agrees", "mean"),
    )
    return behaviour


# ---------------------------------------------------------------
# Behaviour-based clustering
# ---------------------------------------------------------------
def cluster_behaviour(behaviour: pd.DataFrame, n_clusters: int, seed: int = config.RANDOM_STATE) -> pd.Series:
    """
    K-means on the standardized behaviour features. Cluster ids are re-ordered by
    leniency (0 = strictest), so the same id means the same profile in every run.
    The original R code refit k-means on the test set without aligning ids.
    """
    X = StandardScaler().fit_transform(behaviour[BEHAVIOUR_COLS])
    raw = KMeans(n_clusters=n_clusters, n_init=20, random_state=seed).fit_predict(X)
    order = behaviour.groupby(raw)["leniency"].mean().sort_values().index
    remap = {old: new for new, old in enumerate(order)}
    return pd.Series([remap[c] for c in raw], index=behaviour.index, name="cluster")


def silhouette_by_k(behaviour: pd.DataFrame, k_range=config.CLUSTER_K_RANGE) -> pd.DataFrame:
    """Silhouette score for each candidate number of clusters."""
    X = StandardScaler().fit_transform(behaviour[BEHAVIOUR_COLS])
    rows = []
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=20, random_state=config.RANDOM_STATE).fit_predict(X)
        rows.append({"k": k, "silhouette": silhouette_score(X, labels)})
    return pd.DataFrame(rows)


def saved_n_clusters() -> int:
    """Number of clusters chosen in task 3 (falls back to the default)."""
    path = config.OUTPUT_DIR / "task3_chosen_k.json"
    if path.exists():
        return json.loads(path.read_text())["k"]
    return config.DEFAULT_N_CLUSTERS


# ---------------------------------------------------------------
# Panel features for the tweet classifier
# ---------------------------------------------------------------
class PanelFeatures:
    """
    Describes who annotated each tweet.

    Label-free composition (task 2): share of the panel with low education and share
    in the youngest age group.

    Behaviour profile (task 3): annotators are clustered by behaviour on the data the
    object is fitted on; a model then predicts each annotator's cluster from their
    demographics. Only 4 of the 54 dev/test annotators appear in the training set, so
    behaviour can only be transferred to new annotators through demographics. The
    prediction is used for every annotator, seen or not, so train and test features
    are built the same way.
    """

    def __init__(self, n_clusters: int | None = None):
        self.n_clusters = n_clusters

    def fit(self, annotations: pd.DataFrame) -> "PanelFeatures":
        self.n_clusters_ = self.n_clusters or saved_n_clusters()
        behaviour = annotator_behaviour(annotations)
        clusters = cluster_behaviour(behaviour, self.n_clusters_)

        demographics = annotator_demographics(annotations).loc[behaviour.index]
        self.cluster_model_ = make_pipeline(
            OneHotEncoder(handle_unknown="ignore", min_frequency=config.MIN_ANNOTATORS_PER_LEVEL),
            LogisticRegression(max_iter=2000, C=1.0),
        )
        self.cluster_model_.fit(demographics, clusters)
        return self

    def transform(self, annotations: pd.DataFrame) -> pd.DataFrame:
        demographics = annotator_demographics(annotations)
        probs = pd.DataFrame(
            self.cluster_model_.predict_proba(demographics),
            index=demographics.index,
            columns=self.cluster_model_.classes_,
        )
        strict, lenient = probs.columns.min(), probs.columns.max()

        per_row = annotations[[config.ID_COL, config.ANNOTATOR_COL, "education", "age"]].copy()
        per_row["low_education"] = per_row["education"].isin(config.LOW_EDUCATION_LEVELS).astype(int)
        per_row["younger"] = (per_row["age"] == config.YOUNGEST_AGE_GROUP).astype(int)
        per_row["p_lenient"] = per_row[config.ANNOTATOR_COL].map(probs[lenient])
        per_row["p_strict"] = per_row[config.ANNOTATOR_COL].map(probs[strict])

        return per_row.groupby(config.ID_COL).agg(
            panel_low_education=("low_education", "mean"),
            panel_younger=("younger", "mean"),
            panel_p_lenient=("p_lenient", "mean"),
            panel_p_strict=("p_strict", "mean"),
        )
