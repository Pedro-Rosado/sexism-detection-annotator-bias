"""Tweet-level feature matrix, fitted on one split and applied to any other."""
import re

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src import config
from src.annotators import PanelFeatures
from src.data import ExistData
from src.rules import RuleFeatures
from src.text import NgramSelector


def safe_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """XGBoost rejects feature names containing [, ] or <."""
    df.columns = [re.sub(r"[\[\]<>]", "_", str(col)) for col in df.columns]
    return df


class TweetFeatureBuilder:
    """
    Builds the features of the classifier:
      - text: counts of the selected uni/bi/trigrams (task 1)
      - emotions: sentiment and NRC features (task 1, label-free)
      - panel: who annotated the tweet (tasks 2 and 3), optional
      - rules: share of the panel matching YES/NO association rules (task 4), optional

    Everything that uses labels is learned in `fit_transform` from the training
    split only. For the training rows themselves the rule features are cross-fitted
    (computed with rules mined on the other inner folds), so the model does not learn
    to trust rules that were fitted on the very rows it is trained on.
    """

    def __init__(self, use_panel: bool = False, use_rules: bool = False, n_clusters: int | None = None,
                 fixed_rules: RuleFeatures | None = None):
        self.use_panel = use_panel
        self.use_rules = use_rules or fixed_rules is not None
        self.n_clusters = n_clusters
        # Only for the leakage demonstration in task 6: rules mined beforehand on all
        # training tweets and reused as-is (this reproduces the original R design).
        self.fixed_rules = fixed_rules

    # -- helpers ---------------------------------------------------
    def _base_features(self, data: ExistData) -> pd.DataFrame:
        text = self.ngrams_.transform(list(data.tokens))
        text.index = data.tweets.index
        return pd.concat([text, data.emotions], axis=1)

    def _cross_fitted_rules(self, data: ExistData) -> pd.DataFrame:
        folds = StratifiedKFold(config.N_INNER_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
        parts = []
        for fit_idx, apply_idx in folds.split(data.tweets, data.y):
            fit_part = data.subset(data.tweets.index[fit_idx])
            apply_part = data.subset(data.tweets.index[apply_idx])
            rules = RuleFeatures().fit(fit_part.annotations, fit_part.tokens)
            parts.append(rules.transform(apply_part.annotations, apply_part.tokens))
        return pd.concat(parts)

    # -- public API --------------------------------------------------
    def fit_transform(self, data: ExistData) -> pd.DataFrame:
        self.ngrams_ = NgramSelector().fit(list(data.tokens), data.y.to_numpy())
        blocks = [self._base_features(data)]

        if self.use_panel:
            self.panel_ = PanelFeatures(self.n_clusters).fit(data.annotations)
            blocks.append(self.panel_.transform(data.annotations))

        if self.fixed_rules is not None:
            self.rules_ = self.fixed_rules
            blocks.append(self.rules_.transform(data.annotations, data.tokens))
        elif self.use_rules:
            self.rules_ = RuleFeatures().fit(data.annotations, data.tokens)
            blocks.append(self._cross_fitted_rules(data))

        return safe_column_names(pd.concat(blocks, axis=1).loc[data.tweets.index])

    def transform(self, data: ExistData) -> pd.DataFrame:
        blocks = [self._base_features(data)]
        if self.use_panel:
            blocks.append(self.panel_.transform(data.annotations))
        if self.use_rules:
            blocks.append(self.rules_.transform(data.annotations, data.tokens))
        return safe_column_names(pd.concat(blocks, axis=1).loc[data.tweets.index])
