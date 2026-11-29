"""Tweet cleaning and keyness-based n-gram selection."""
import re
import unicodedata
from functools import lru_cache

import numpy as np
import pandas as pd
import simplemma
from nltk.tokenize import TweetTokenizer
from sklearn.feature_extraction.text import CountVectorizer

from src import config

# Snowball English stopword list (what quanteda uses for stopwords("en")).
SNOWBALL_STOPWORDS = set(
    """
    i me my myself we our ours ourselves you your yours yourself yourselves he him his
    himself she her hers herself it its itself they them their theirs themselves what
    which who whom this that these those am is are was were be been being have has had
    having do does did doing would should could ought i'm you're he's she's it's we're
    they're i've you've we've they've i'd you'd he'd she'd we'd they'd i'll you'll
    he'll she'll we'll they'll isn't aren't wasn't weren't hasn't haven't hadn't
    doesn't don't didn't won't wouldn't shan't shouldn't can't cannot couldn't mustn't
    let's that's who's what's here's there's when's where's why's how's a an the and
    but if or because as until while of at by for with about against between into
    through during before after above below to from up down in out on off over under
    again further then once here there when where why how all any both each few more
    most other some such no nor not only own same so than too very will
    """.split()
)

URL_PATTERN = re.compile(r"https?://\S+")
MENTION_PATTERN = re.compile(r"@\w+")
NUMBER_PATTERN = re.compile(r"[\d.,:/%]+")
TOKENIZER = TweetTokenizer(preserve_case=False)


# ---------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------
def is_punctuation(token: str) -> bool:
    """True if every character is punctuation (quanteda's remove_punct = TRUE)."""
    return all(unicodedata.category(char).startswith("P") for char in token)


@lru_cache(maxsize=None)
def lemmatize(token: str) -> str:
    """Dictionary-based lemmatization, one word at a time (like textstem)."""
    return simplemma.lemmatize(token, lang="en")


def clean_tweet(text: str) -> list:
    """
    Tokens of one tweet: URLs and mentions removed, "#" stripped from hashtags,
    punctuation and numbers removed, lowercased, stopwords removed, lemmatized.
    """
    text = URL_PATTERN.sub(" ", text or "")
    text = MENTION_PATTERN.sub(" ", text)
    text = text.replace("#", " ")  # keep the hashtag word: "#MeToo" -> "metoo"
    text = text.replace("\u2019", "'").replace("\u2018", "'")  # curly apostrophes: "don’t" -> "don't"

    tokens = TOKENIZER.tokenize(text)
    tokens = [t for t in tokens if not is_punctuation(t) and not NUMBER_PATTERN.fullmatch(t)]
    tokens = [t for t in tokens if len(t) > 1]  # stray letters left by contractions or typos
    tokens = [t for t in tokens if t not in SNOWBALL_STOPWORDS and t not in config.EXTRA_STOPWORDS]

    # Lemmatize, then drop domain stopwords that lemmatization recreates ("making" -> "make")
    lemmas = [lemmatize(t) for t in tokens]
    return [t for t in lemmas if t not in config.EXTRA_STOPWORDS]


def make_ngrams(tokens: list, n: int) -> list:
    """Contiguous n-grams joined with "_" (quanteda's tokens_ngrams format)."""
    if n == 1:
        return list(tokens)
    return ["_".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


# ---------------------------------------------------------------
# Keyness (chi-squared with Yates correction, as quanteda::textstat_keyness)
# ---------------------------------------------------------------
def keyness_table(token_lists: list, y: np.ndarray, n: int, min_term_freq: int) -> pd.DataFrame:
    """
    Keyness of each n-gram for the YES group against the NO group.

    Positive chi2 = over-represented in sexist tweets. Only n-grams that occur at
    least `min_term_freq` times and contain a letter are scored.
    """
    vectorizer = CountVectorizer(analyzer=lambda tokens: make_ngrams(tokens, n))
    counts = vectorizer.fit_transform(token_lists)
    terms = vectorizer.get_feature_names_out()

    # Keep frequent n-grams that contain at least one letter
    total = np.asarray(counts.sum(axis=0)).ravel()
    has_letter = np.array([bool(re.search(r"[a-zA-Z]", t)) for t in terms])
    keep = (total >= min_term_freq) & has_letter
    counts, terms = counts[:, keep], terms[keep]

    # 2x2 table per term: (term, other terms) x (YES group, NO group)
    is_yes = np.asarray(y) == 1
    a = np.asarray(counts[is_yes].sum(axis=0)).ravel().astype(float)  # term in YES
    c = np.asarray(counts[~is_yes].sum(axis=0)).ravel().astype(float)  # term in NO
    b = a.sum() - a  # other terms in YES
    d = c.sum() - c  # other terms in NO
    n_total = a + b + c + d

    numerator = np.clip(np.abs(a * d - b * c) - n_total / 2, 0, None) ** 2 * n_total
    denominator = (a + b) * (c + d) * (a + c) * (b + d)
    chi2 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    sign = np.where(a / (a + b) > c / (c + d), 1, -1)

    table = pd.DataFrame({"feature": terms, "chi2": sign * chi2, "n_target": a, "n_reference": c})
    return table.sort_values("chi2", ascending=False).reset_index(drop=True)


class NgramSelector:
    """
    Selects the most YES-discriminant unigrams, bigrams and trigrams on the data it
    is fitted on, and counts them in any set of tweets. Fitted inside each CV fold
    so the selection never sees the labels of the tweets it is evaluated on.
    """

    def __init__(
        self,
        n_unigrams: int = config.N_TOP_UNIGRAMS,
        n_bigrams: int = config.N_TOP_BIGRAMS,
        n_trigrams: int = config.N_TOP_TRIGRAMS,
        min_term_freq: int = config.MIN_TERM_FREQ,
    ):
        self.sizes = {1: n_unigrams, 2: n_bigrams, 3: n_trigrams}
        self.min_term_freq = min_term_freq

    def fit(self, token_lists: list, y: np.ndarray) -> "NgramSelector":
        self.selected_ = {}
        for n, size in self.sizes.items():
            table = keyness_table(token_lists, y, n, self.min_term_freq)
            if n > 1:  # exclude generic gender n-grams
                table = table[~table["feature"].str.contains(config.GENDER_FILTER, regex=True)]
            self.selected_[n] = list(table["feature"].head(size))
        return self

    def transform(self, token_lists: list) -> pd.DataFrame:
        blocks = []
        prefixes = {1: "uni", 2: "bi", 3: "tri"}
        for n, terms in self.selected_.items():
            vectorizer = CountVectorizer(analyzer=lambda tokens, n=n: make_ngrams(tokens, n), vocabulary=terms)
            counts = vectorizer.transform(token_lists).toarray()
            blocks.append(pd.DataFrame(counts, columns=[f"{prefixes[n]}_{t}" for t in terms]))
        return pd.concat(blocks, axis=1)
