"""
Task 5 - Predict individual annotator decisions with collaborative filtering.

Annotators are users, tweets are items, labels are 0/1 ratings. 20% of the training
annotations are hidden (every tweet keeps at least one visible label) and predicted
from the rest. User-based CF is compared with simple baselines, because a CF model
is only useful if it beats "what did the other annotators of this tweet say?".

Why this is not used in task 6: CF needs the annotator's own history and other
labels on the same tweet. Only 4 of the 54 dev/test annotators appear in the
training set, and test tweets have no labels at all.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, roc_auc_score

from src import config
from src.data import load_annotations
from src.reporting import save_table, section

HOLDOUT_SHARE = 0.2
N_NEIGHBOURS = 30
MIN_CO_RATED = 3


def hide_annotations(annotations: pd.DataFrame) -> np.ndarray:
    """Boolean mask of hidden annotations: ~20%, never all the labels of one tweet."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    hidden = rng.random(len(annotations)) < HOLDOUT_SHARE
    hidden_per_tweet = pd.Series(hidden).groupby(annotations[config.ID_COL].to_numpy()).transform("sum").to_numpy()
    size_per_tweet = annotations.groupby(config.ID_COL)[config.ID_COL].transform("size").to_numpy()
    all_hidden = hidden_per_tweet == size_per_tweet
    first_of_tweet = ~annotations[config.ID_COL].duplicated().to_numpy()
    hidden[all_hidden & first_of_tweet] = False  # keep one label visible
    return hidden


def user_similarity(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Cosine similarity between annotators on mean-centred ratings over co-rated tweets
    (recommenderlab's UBCF with normalisation); pairs with < 3 co-rated tweets get 0.
    """
    centred = ratings.sub(ratings.mean(axis=1), axis=0)
    observed = ratings.notna().astype(float).to_numpy()
    values = centred.fillna(0).to_numpy()

    dot = values @ values.T
    norms_sq = (values ** 2) @ observed.T  # sum of squares of u over items co-rated with v
    similarity = dot / np.sqrt(norms_sq * norms_sq.T + 1e-12)
    co_rated = observed @ observed.T
    similarity[co_rated < MIN_CO_RATED] = 0
    np.fill_diagonal(similarity, 0)
    return pd.DataFrame(similarity, index=ratings.index, columns=ratings.index)


def predict_ubcf(visible: pd.DataFrame, hidden: pd.DataFrame) -> np.ndarray:
    """
    Prediction for (annotator u, tweet i): u's mean plus the similarity-weighted mean
    deviation of the most similar annotators who labelled tweet i.
    """
    ratings = visible.pivot(index=config.ANNOTATOR_COL, columns=config.ID_COL, values=config.TARGET_COL)
    similarity = user_similarity(ratings)
    user_mean = ratings.mean(axis=1)
    deviations = ratings.sub(user_mean, axis=0)

    predictions = []
    for annotator, tweet in zip(hidden[config.ANNOTATOR_COL], hidden[config.ID_COL]):
        raters = deviations[tweet].dropna()
        weights = similarity.loc[annotator, raters.index]
        top = weights[weights > 0].nlargest(N_NEIGHBOURS)
        base = user_mean.get(annotator, visible[config.TARGET_COL].mean())
        if top.empty:
            predictions.append(base)
        else:
            predictions.append(base + np.dot(top, raters[top.index]) / top.sum())
    return np.clip(predictions, 0, 1)


def baselines(visible: pd.DataFrame, hidden: pd.DataFrame) -> dict:
    """Simple predictors of each hidden label from the visible ones."""
    global_mean = visible[config.TARGET_COL].mean()
    annotator_mean = visible.groupby(config.ANNOTATOR_COL)[config.TARGET_COL].mean()
    tweet_mean = visible.groupby(config.ID_COL)[config.TARGET_COL].mean()

    # Annotator leniency on the visible labels: own label minus the tweet's visible mean
    visible = visible.assign(deviation=visible[config.TARGET_COL] - visible[config.ID_COL].map(tweet_mean))
    leniency = visible.groupby(config.ANNOTATOR_COL)["deviation"].mean()

    tweet_part = hidden[config.ID_COL].map(tweet_mean).to_numpy()
    return {
        "global mean": np.full(len(hidden), global_mean),
        "annotator mean": hidden[config.ANNOTATOR_COL].map(annotator_mean).fillna(global_mean).to_numpy(),
        "other annotators of the tweet": tweet_part,
        "tweet mean + annotator leniency": np.clip(
            tweet_part + hidden[config.ANNOTATOR_COL].map(leniency).fillna(0).to_numpy(), 0, 1
        ),
    }


def main() -> None:
    annotations = load_annotations(config.TRAIN_FILE).reset_index(drop=True)
    hidden_mask = hide_annotations(annotations)
    visible, hidden = annotations[~hidden_mask], annotations[hidden_mask]
    print(f"Visible: {len(visible)} annotations | hidden: {len(hidden)}")

    predictions = baselines(visible, hidden)
    predictions["user-based CF"] = predict_ubcf(visible, hidden)

    section("Predicting hidden annotator labels")
    y = hidden[config.TARGET_COL].to_numpy()
    rows = [
        {
            "method": name,
            "auc": roc_auc_score(y, pred),
            "rmse": np.sqrt(mean_squared_error(y, pred)),
            "accuracy": ((pred >= 0.5).astype(int) == y).mean(),
        }
        for name, pred in predictions.items()
    ]
    save_table(pd.DataFrame(rows).sort_values("auc", ascending=False), "task5_cf_results")

    # Can CF be applied to the dev/test panels?
    section("Overlap of dev/test annotators with training annotators")
    train_annotators = set(annotations[config.ANNOTATOR_COL])
    for name, path in [("dev", config.DEV_FILE), ("test", config.TEST_FILE)]:
        split_annotators = set(load_annotations(path)[config.ANNOTATOR_COL])
        print(f"{name}: {len(split_annotators & train_annotators)} of {len(split_annotators)} annotators seen in training")


if __name__ == "__main__":
    main()
