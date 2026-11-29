"""
Reference text models: TF-IDF and sentence embeddings with a regularized logistic
regression. They answer "how good is the hand-picked feature set?" and are used to
compare training on hard (majority) labels with training on soft labels (YES share).
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src import config
from src.data import ExistData
from src.text import make_ngrams


# ---------------------------------------------------------------
# Sentence embeddings (computed once per split and cached)
# ---------------------------------------------------------------
def embed_tweets(data: ExistData, split_name: str) -> pd.DataFrame:
    """Sentence embeddings of the raw tweets, one row per tweet id, cached in outputs/."""
    cache = config.OUTPUT_DIR / f"embeddings_{split_name}.pkl"
    if cache.exists():
        return pd.read_pickle(cache).loc[data.tweets.index]

    from sentence_transformers import SentenceTransformer  # heavy import, only when needed

    model = SentenceTransformer(config.EMBEDDING_MODEL)
    vectors = model.encode(list(data.tweets[config.TEXT_COL]), batch_size=32, show_progress_bar=True,
                           normalize_embeddings=True)
    embeddings = pd.DataFrame(vectors, index=data.tweets.index, columns=[f"e{i}" for i in range(vectors.shape[1])])
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    embeddings.to_pickle(cache)
    return embeddings


# ---------------------------------------------------------------
# Logistic regression on TF-IDF or on embeddings, with hard or soft labels
# ---------------------------------------------------------------
def unigrams_and_bigrams(tokens: list) -> list:
    return make_ngrams(tokens, 1) + make_ngrams(tokens, 2)


class TextLogit:
    """
    Logistic regression on one text representation.

    representation: "tfidf" (uni+bigrams of the clean tokens, fitted on the training
                    split) or "embeddings" (a precomputed table indexed by tweet id).
    soft: train on the share of YES votes instead of the majority label. Each tweet is
          duplicated as a YES row weighted by its YES share and a NO row weighted by the
          rest, which is the cross-entropy against the soft label.
    """

    def __init__(self, representation: str, C: float, soft: bool = False, embeddings: pd.DataFrame | None = None):
        self.representation = representation
        self.C = C
        self.soft = soft
        self.embeddings = embeddings

    def _matrix(self, data: ExistData, fit: bool):
        if self.representation == "embeddings":
            return self.embeddings.loc[data.tweets.index].to_numpy()
        if fit:
            self.vectorizer_ = TfidfVectorizer(analyzer=unigrams_and_bigrams, min_df=2, sublinear_tf=True)
            return self.vectorizer_.fit_transform(list(data.tokens))
        return self.vectorizer_.transform(list(data.tokens))

    def fit(self, data: ExistData) -> "TextLogit":
        X = self._matrix(data, fit=True)
        self.model_ = LogisticRegression(C=self.C, max_iter=5000)
        if self.soft:
            share = data.tweets["yes_share"].to_numpy()
            stacked = sparse.vstack([X, X]) if sparse.issparse(X) else np.vstack([X, X])
            labels = np.r_[np.ones(len(share)), np.zeros(len(share))]
            self.model_.fit(stacked, labels, sample_weight=np.r_[share, 1 - share])
        else:
            self.model_.fit(X, data.y)
        return self

    def predict_proba(self, data: ExistData) -> np.ndarray:
        return self.model_.predict_proba(self._matrix(data, fit=False))[:, 1]


def cv_text_model(train: ExistData, make_model) -> tuple:
    """
    Out-of-fold probabilities for each C in the grid, on the same stratified folds as
    modelling.cross_validate. Returns the best C (mean fold AUC) and its OOF series.
    """
    folds = StratifiedKFold(config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    ids = train.tweets.index
    results = {}
    for C in config.TEXT_MODEL_C_GRID:
        oof, fold_auc = pd.Series(np.nan, index=ids), []
        for train_idx, val_idx in folds.split(train.tweets, train.y):
            fit_part, val_part = train.subset(ids[train_idx]), train.subset(ids[val_idx])
            proba = make_model(C).fit(fit_part).predict_proba(val_part)
            oof.loc[val_part.tweets.index] = proba
            fold_auc.append(roc_auc_score(val_part.y, proba))
        results[C] = (np.mean(fold_auc), np.std(fold_auc), oof)
    best_C = max(results, key=lambda c: results[c][0])
    return best_C, results[best_C]
