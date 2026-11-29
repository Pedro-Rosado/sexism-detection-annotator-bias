"""Sentiment and emotion features (label-free, computed once per dataset)."""
import re
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

NRC_CATEGORIES = [
    "anger", "anticipation", "disgust", "fear", "joy",
    "negative", "positive", "sadness", "surprise", "trust",
]
WORD_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def load_nrc_lexicon(path: Path) -> dict:
    """NRC Emotion Lexicon (word-level file) as {word: set of categories}."""
    lexicon = pd.read_csv(
        path, sep="\t", header=None, names=["word", "category", "flag"], keep_default_na=False
    )
    lexicon = lexicon[lexicon["flag"] == 1]
    return lexicon.groupby("word")["category"].apply(set).to_dict()


def nrc_counts(texts: pd.Series, lexicon: dict) -> pd.DataFrame:
    """Number of words of each NRC category in each tweet (like syuzhet::get_nrc_sentiment)."""
    rows = []
    for text in texts.fillna(""):
        counts = dict.fromkeys(NRC_CATEGORIES, 0)
        for word in WORD_PATTERN.findall(text.lower()):
            for category in lexicon.get(word, ()):
                counts[category] += 1
        rows.append(counts)
    return pd.DataFrame(rows, index=texts.index)


def emotion_features(texts: pd.Series, lexicon: dict) -> pd.DataFrame:
    """
    Sentiment polarity plus the NRC counts and the composite emotion features of the
    original project. VADER replaces syuzhet for polarity (built for social media).
    "low_trust = 1 - trust" was dropped: it is perfectly collinear with trust.
    """
    analyzer = SentimentIntensityAnalyzer()
    nrc = nrc_counts(texts, lexicon)

    features = pd.DataFrame(index=texts.index)
    features["sentiment"] = [analyzer.polarity_scores(t)["compound"] for t in texts.fillna("")]
    for category in ["positive", "negative", "disgust", "sadness", "trust"]:
        features[f"nrc_{category}"] = nrc[category]

    # Composite scores
    features["emotion_intensity"] = nrc[["anger", "disgust", "fear", "sadness", "negative"]].sum(axis=1)
    features["anger_disgust_sum"] = nrc["anger"] + nrc["disgust"]

    # Binary interactions (counts > 0.2 means at least one word of the category)
    features["anger_and_disgust"] = ((nrc["anger"] > 0) & (nrc["disgust"] > 0)).astype(int)
    features["anger_and_sadness"] = ((nrc["anger"] > 0) & (nrc["sadness"] > 0)).astype(int)
    features["disgust_and_low_trust"] = ((nrc["disgust"] > 0) & (nrc["trust"] == 0)).astype(int)
    return features
