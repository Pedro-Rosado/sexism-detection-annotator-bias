"""
Predict the unlabelled test tweets with the final model.

The final model is the one with the best CV AUC in extension 2 (sentence embeddings
+ logistic regression; hard or soft labels), with its CV-tuned threshold. If the
extensions have not been run, it falls back to the task 6 model. Predictions are
made per tweet and written to every annotation row of that tweet, in the format of
the test file.
"""
import json

import pandas as pd

from src import config
from src.data import load_annotations, load_splits
from src.modelling import fit_and_predict
from src.textmodels import TextLogit, embed_tweets
from task6_improve_classifier import FEATURE_SETS, baseline_model


def task6_prediction(train, test) -> tuple:
    """Fallback: the task 6 model with the feature set that had the best CV AUC."""
    model_name, factory, params = baseline_model()
    results = pd.read_csv(config.OUTPUT_DIR / "task6_cv_feature_sets.csv")
    results = results[results["features"].isin(FEATURE_SETS)]  # excludes the leaky demonstration
    best = results.loc[results["cv_auc_mean"].idxmax()]
    _, _, _, (proba,) = fit_and_predict(train, [test], FEATURE_SETS[best["features"]], factory, params)
    return proba, float(best["threshold"]), f"{model_name} with {best['features']}"


def embedding_prediction(train, test, choice: dict) -> tuple:
    """The final text model chosen in extension 2."""
    embeddings = pd.concat([embed_tweets(train, "train"), embed_tweets(test, "test")])
    soft = choice["model"].endswith("soft labels")
    model = TextLogit("embeddings", choice["C"], soft=soft, embeddings=embeddings).fit(train)
    return model.predict_proba(test), choice["threshold"], choice["model"]


def main() -> None:
    train, _, test = load_splits(include_test=True)

    final_file = config.OUTPUT_DIR / "final_model.json"
    if final_file.exists():
        proba, threshold, description = embedding_prediction(train, test, json.loads(final_file.read_text()))
    else:
        proba, threshold, description = task6_prediction(train, test)
    print(f"Model: {description} | decision threshold (tuned in CV): {threshold}")

    tweet_predictions = pd.DataFrame(
        {"probability_sexist": proba, "label": ["YES" if p >= threshold else "NO" for p in proba]},
        index=test.tweets.index,
    )
    results = load_annotations(config.TEST_FILE).join(tweet_predictions, on=config.ID_COL)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.OUTPUT_DIR / "test_predictions.csv", index=False)
    print(f"{len(tweet_predictions)} tweets predicted, {tweet_predictions['label'].eq('YES').mean():.1%} as sexist")
    print(f"Saved to {config.OUTPUT_DIR / 'test_predictions.csv'}")


if __name__ == "__main__":
    main()
