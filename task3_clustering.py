"""
Task 3 - Cluster annotators by how they label (not by who they are).

Behaviour features per annotator: YES rate, leniency against co-annotators and
agreement with the majority of the others. The number of clusters is chosen by
silhouette, stability is measured with a bootstrap (adjusted Rand index), k-means
is cross-checked against Ward hierarchical clustering, and the clusters are then
profiled by demographics.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from src import config
from src.annotators import (BEHAVIOUR_COLS, annotator_behaviour, annotator_demographics, cluster_behaviour,
                            group_rare_levels, silhouette_by_k)
from src.data import load_annotations
from src.reporting import save_figure, save_table, section

N_STABILITY_RUNS = 200


def bootstrap_stability(behaviour: pd.DataFrame, k: int) -> pd.Series:
    """
    Resample annotators with replacement, recluster, and compare with the reference
    clustering on the resampled annotators (adjusted Rand index; 1 = identical).
    """
    reference = cluster_behaviour(behaviour, k)
    rng = np.random.default_rng(config.RANDOM_STATE)
    scores = []
    for run in range(N_STABILITY_RUNS):
        sample = behaviour.iloc[rng.integers(0, len(behaviour), len(behaviour))]
        sample = sample[~sample.index.duplicated()]
        labels = cluster_behaviour(sample, k, seed=run)
        scores.append(adjusted_rand_score(reference.loc[sample.index], labels))
    return pd.Series(scores)


def demographic_association(clusters: pd.Series, demographics: pd.DataFrame) -> pd.DataFrame:
    """Chi-squared test and Cramer's V between cluster membership and each demographic."""
    rows = []
    for col in config.DEMOGRAPHIC_COLS:
        table = pd.crosstab(demographics.loc[clusters.index, col], clusters)
        chi2, p_value, dof, _ = stats.chi2_contingency(table)
        cramers_v = np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))
        rows.append({"variable": col, "chi2": chi2, "df": dof, "p_value": p_value, "cramers_v": cramers_v})
    return pd.DataFrame(rows)


def main() -> None:
    annotations = load_annotations(config.TRAIN_FILE)
    behaviour = annotator_behaviour(annotations)
    demographics = group_rare_levels(annotator_demographics(annotations))

    # --- Choose k ---------------------------------------------------------
    section("Silhouette score by number of clusters")
    silhouettes = silhouette_by_k(behaviour)
    save_table(silhouettes, "task3_silhouette")
    k = int(silhouettes.loc[silhouettes["silhouette"].idxmax(), "k"])
    print(f"\nChosen k = {k}")

    # --- Stability and agreement with hierarchical clustering ------------
    section("Stability")
    stability = bootstrap_stability(behaviour, k)
    X = StandardScaler().fit_transform(behaviour[BEHAVIOUR_COLS])
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    clusters = cluster_behaviour(behaviour, k)
    print(f"Bootstrap ARI: median {stability.median():.3f} "
          f"(5th-95th percentile {stability.quantile(0.05):.3f}-{stability.quantile(0.95):.3f})")
    print(f"Agreement k-means vs Ward (ARI): {adjusted_rand_score(clusters, ward):.3f}")

    # --- Profile the clusters --------------------------------------------
    section("Cluster profiles (0 = strictest)")
    profile = behaviour.join(clusters).groupby("cluster").agg(
        n_annotators=("yes_rate", "size"),
        yes_rate=("yes_rate", "mean"),
        leniency=("leniency", "mean"),
        agreement=("agreement", "mean"),
    )
    save_table(profile, "task3_cluster_profiles", index=True)

    section("Is cluster membership explained by demographics?")
    save_table(demographic_association(clusters, demographics), "task3_cluster_demographics")

    # --- Plot ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(behaviour["leniency"], behaviour["agreement"], c=clusters, cmap="viridis", s=18)
    ax.set_xlabel("Leniency (own label minus co-annotators' mean)")
    ax.set_ylabel("Agreement with the majority of co-annotators")
    ax.set_title(f"Annotator clusters by labelling behaviour (k = {k})")
    ax.legend(*scatter.legend_elements(), title="cluster")
    save_figure(fig, "task3_clusters")

    # --- Save for task 6 ------------------------------------------------------
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (config.OUTPUT_DIR / "task3_chosen_k.json").write_text(json.dumps({"k": k}))
    behaviour.join(clusters).to_csv(config.OUTPUT_DIR / "task3_annotator_clusters.csv")


if __name__ == "__main__":
    main()
