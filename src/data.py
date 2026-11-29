"""Loading the EXIST files and building the tweet-level table."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src import config
from src.emotions import emotion_features
from src.text import clean_tweet

# The dev and test files name some columns differently from the training file.
COLUMN_ALIASES = {"annotator": "annotator_id", "age_group": "age", "study_level": "education"}


def load_annotations(path: Path) -> pd.DataFrame:
    """One row per (tweet, annotator), with harmonized column names and a 0/1 target if labelled."""
    df = pd.read_csv(path).rename(columns=COLUMN_ALIASES)
    if config.LABEL_COL in df.columns:
        df[config.TARGET_COL] = (df[config.LABEL_COL] == "YES").astype(int)
    return df


def build_tweet_table(annotations: pd.DataFrame) -> pd.DataFrame:
    """
    One row per tweet. With labels, adds:
      - yes_share: share of the panel that labelled the tweet YES (soft label)
      - is_sexist: majority vote, ties (3 vs 3) resolved as YES

    The same tie rule is used everywhere in the project. The original R code used
    YES in task 1 and NO in task 6, so 12% of the training labels differed.
    """
    tweets = (
        annotations.groupby(config.ID_COL)
        .agg(tweet=(config.TEXT_COL, "first"), n_annotators=(config.ANNOTATOR_COL, "size"))
    )
    if config.TARGET_COL in annotations.columns:
        tweets["yes_share"] = annotations.groupby(config.ID_COL)[config.TARGET_COL].mean()
        tweets[config.TARGET_COL] = (tweets["yes_share"] >= 0.5).astype(int)
    return tweets


@dataclass
class ExistData:
    """Everything the models need for one split, aligned on the tweet id."""

    annotations: pd.DataFrame  # one row per (tweet, annotator)
    tweets: pd.DataFrame  # one row per tweet, indexed by id
    tokens: pd.Series  # clean lemmatized tokens per tweet id
    emotions: pd.DataFrame  # sentiment and emotion features per tweet id

    @property
    def y(self) -> pd.Series:
        return self.tweets[config.TARGET_COL]

    def subset(self, tweet_ids) -> "ExistData":
        """Restrict to a set of tweets (used to build the CV folds)."""
        tweet_ids = pd.Index(tweet_ids)
        return ExistData(
            annotations=self.annotations[self.annotations[config.ID_COL].isin(tweet_ids)],
            tweets=self.tweets.loc[tweet_ids],
            tokens=self.tokens.loc[tweet_ids],
            emotions=self.emotions.loc[tweet_ids],
        )


def prepare_split(path: Path, nrc_lexicon: dict) -> ExistData:
    """Load one CSV and compute all label-free per-tweet inputs."""
    annotations = load_annotations(path)
    tweets = build_tweet_table(annotations)
    tokens = tweets[config.TEXT_COL].apply(clean_tweet)
    emotions = emotion_features(tweets[config.TEXT_COL], nrc_lexicon)
    return ExistData(annotations=annotations, tweets=tweets, tokens=tokens, emotions=emotions)


def load_splits(include_test: bool = False) -> tuple:
    """Train and dev splits (and the unlabelled test split if asked), ready for modelling."""
    from src.emotions import load_nrc_lexicon  # local import keeps this module light

    nrc = load_nrc_lexicon(config.NRC_FILE)
    splits = [prepare_split(config.TRAIN_FILE, nrc), prepare_split(config.DEV_FILE, nrc)]
    if include_test:
        splits.append(prepare_split(config.TEST_FILE, nrc))
    return tuple(splits)
