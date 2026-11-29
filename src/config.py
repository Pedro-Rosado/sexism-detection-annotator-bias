"""Project-wide settings: paths, preprocessing choices and model parameters."""
import os
from pathlib import Path

# ---------------------------------------------------------------
# Paths (override the data folder with the EXIST_DATA_DIR environment variable)
# ---------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("EXIST_DATA_DIR", ROOT_DIR / "data"))
OUTPUT_DIR = Path(os.environ.get("EXIST_OUTPUT_DIR", ROOT_DIR / "outputs"))

TRAIN_FILE = DATA_DIR / "EXIST2025_train.csv"
DEV_FILE = DATA_DIR / "EXIST2025_dev_labeled.csv"
TEST_FILE = DATA_DIR / "EXIST_test_nolabel.csv"
NRC_FILE = DATA_DIR / "NRC-Emotion-Lexicon-Wordlevel-v0.92.txt"

# ---------------------------------------------------------------
# Column names (the dev and test files use different names; see data.py)
# ---------------------------------------------------------------
ID_COL = "id_EXIST"
TEXT_COL = "tweet"
ANNOTATOR_COL = "annotator_id"
LABEL_COL = "label_task1_1"
TARGET_COL = "is_sexist"  # 1 = YES, 0 = NO
DEMOGRAPHIC_COLS = ["gender", "age", "ethnicity", "education", "country"]

# ---------------------------------------------------------------
# Reproducibility and evaluation
# ---------------------------------------------------------------
RANDOM_STATE = 42
N_FOLDS = 5  # outer cross-validation folds (stratified, at tweet level)
N_INNER_FOLDS = 3  # cross-fitting folds for the association-rule features
N_BOOTSTRAP = 2000  # resamples for the confidence intervals on the dev set
DECISION_THRESHOLD = 0.5

# ---------------------------------------------------------------
# Text features
# ---------------------------------------------------------------
MIN_TERM_FREQ = 5
N_TOP_UNIGRAMS = 20
N_TOP_BIGRAMS = 7
N_TOP_TRIGRAMS = 5

# Domain stopwords. "sexual" and "tit" from the original list were removed:
# in a sexism dataset they are likely to be informative, not noise.
EXTRA_STOPWORDS = {
    "😭", "😂", "🚩", "🤣", "🤮", "tell", "call", "day", "try", "really", "yes",
    "give", "take", "like", "just", "even", "get", "make", "go", "can", "know", "us",
    "one", "still", "use", "need", "thing", "now", "way", "say", "see", "come",
    "i'm", "it's", "don't", "also", "think", "she's",
}

# Bigrams/trigrams containing a generic gender word are excluded from selection,
# so the model does not just learn the topic. Words are matched between the "_"
# separators of the n-gram (the original \b version never matched "woman_xxx").
GENDER_WORDS = r"(?:woman|man|female|girl|male|equality|rights|gender|diversity|empowerment|justice)"
GENDER_FILTER = rf"(?:^|_){GENDER_WORDS}(?:_|$)"

# ---------------------------------------------------------------
# Annotator features (tasks 2, 3 and 6)
# ---------------------------------------------------------------
LOW_EDUCATION_LEVELS = {"Less than high school diploma", "High school degree or equivalent"}
YOUNGEST_AGE_GROUP = "18-22"
MIN_ANNOTATORS_PER_LEVEL = 5  # rarer countries/ethnicities are grouped as "Other"
CLUSTER_K_RANGE = range(2, 7)
DEFAULT_N_CLUSTERS = 3  # used if task 3 has not been run yet

# ---------------------------------------------------------------
# Association rules (tasks 4 and 6)
# ---------------------------------------------------------------
# Frequent, label-free words chosen in the original analysis ("amp" was an
# HTML-entity artefact and is dropped).
RULE_WORDS = [
    "woman", "man", "good", "people", "look", "think", "want", "gender", "fuck",
    "right", "girl", "time", "love", "work", "feel", "sex", "hate", "bitch", "feminism",
]
RULE_MIN_SUPPORT = 0.001
RULE_MIN_CONFIDENCE = 0.90
RULE_MIN_LIFT_YES = 2.0
RULE_MIN_LIFT_NO = 1.5
RULE_MAX_LEN = 5

# ---------------------------------------------------------------
# Extensions: text baselines and soft labels
# ---------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
TEXT_MODEL_C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]  # inverse regularization strength for the logistic models
