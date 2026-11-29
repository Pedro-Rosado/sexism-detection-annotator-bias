"""Association rules between annotator demographics, tweet words and labels."""
from itertools import combinations

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

from src import config

LABEL_YES, LABEL_NO = "label=YES", "label=NO"


def build_transactions(annotations: pd.DataFrame, tokens: pd.Series, include_label: bool) -> pd.DataFrame:
    """
    One boolean row per annotation with items such as "gender=F", "word=woman" and
    "label=YES". A word item is present if the lemmatized tweet contains it at least
    once (the original R code required exactly one occurrence).
    """
    items = pd.DataFrame(index=annotations.index)
    for col in config.DEMOGRAPHIC_COLS:
        dummies = pd.get_dummies(annotations[col].astype(str), prefix=col, prefix_sep="=")
        items = items.join(dummies.astype(bool))

    tweet_words = annotations[config.ID_COL].map(tokens.apply(set))
    for word in config.RULE_WORDS:
        items[f"word={word}"] = tweet_words.apply(lambda words, w=word: w in words).to_numpy()

    if include_label:
        items[LABEL_YES] = annotations[config.TARGET_COL].to_numpy() == 1
        items[LABEL_NO] = ~items[LABEL_YES]
    return items


def remove_redundant(rules: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rules for which a more general rule (a subset of the left-hand side, same
    right-hand side) has the same or higher confidence (arules::is.redundant).
    """
    best_conf = {(lhs, rhs): conf for lhs, rhs, conf in zip(rules["lhs"], rules["rhs"], rules["confidence"])}
    keep = []
    for lhs, rhs, conf in zip(rules["lhs"], rules["rhs"], rules["confidence"]):
        redundant = any(
            best_conf.get((frozenset(sub), rhs), -1) >= conf
            for size in range(1, len(lhs))
            for sub in combinations(lhs, size)
        )
        keep.append(not redundant)
    return rules[keep]


def mine_label_rules(transactions: pd.DataFrame) -> pd.DataFrame:
    """Non-redundant rules that predict label=YES or label=NO, sorted by lift."""
    itemsets = fpgrowth(
        transactions, min_support=config.RULE_MIN_SUPPORT, use_colnames=True, max_len=config.RULE_MAX_LEN
    )
    rules = association_rules(
        itemsets, num_itemsets=len(transactions), metric="confidence", min_threshold=config.RULE_MIN_CONFIDENCE
    )

    # Keep rules whose right-hand side is exactly one label and whose left side has no label
    labels = {LABEL_YES, LABEL_NO}
    rules = rules[rules["consequents"].apply(lambda c: len(c) == 1 and next(iter(c)) in labels)]
    rules = rules[rules["antecedents"].apply(lambda a: not (a & labels))]
    rules = rules.assign(lhs=rules["antecedents"].apply(frozenset), rhs=rules["consequents"].apply(lambda c: next(iter(c))))

    min_lift = np.where(rules["rhs"] == LABEL_YES, config.RULE_MIN_LIFT_YES, config.RULE_MIN_LIFT_NO)
    rules = rules[rules["lift"] >= min_lift]
    rules = remove_redundant(rules)
    return rules[["lhs", "rhs", "support", "confidence", "lift"]].sort_values("lift", ascending=False).reset_index(drop=True)


def rule_matches(transactions: pd.DataFrame, rules: pd.DataFrame) -> np.ndarray:
    """Boolean array: does each annotation satisfy at least one of the rules?"""
    matched = np.zeros(len(transactions), dtype=bool)
    columns = set(transactions.columns)
    for lhs in rules["lhs"]:
        if not lhs <= columns:  # an item never seen in this data cannot match
            continue
        matched |= transactions[list(lhs)].to_numpy().all(axis=1)
    return matched


class RuleFeatures:
    """
    Share of a tweet's panel that matches a YES rule / a NO rule.

    Rules are mined only on the annotations the object is fitted on. The original R
    code mined them on the whole training set and used them as features on that same
    set, so the cross-validation scores of task 6 were inflated.
    """

    def fit(self, annotations: pd.DataFrame, tokens: pd.Series) -> "RuleFeatures":
        rules = mine_label_rules(build_transactions(annotations, tokens, include_label=True))
        self.yes_rules_ = rules[rules["rhs"] == LABEL_YES]
        self.no_rules_ = rules[rules["rhs"] == LABEL_NO]
        return self

    def transform(self, annotations: pd.DataFrame, tokens: pd.Series) -> pd.DataFrame:
        transactions = build_transactions(annotations, tokens, include_label=False)
        per_row = pd.DataFrame(
            {
                config.ID_COL: annotations[config.ID_COL].to_numpy(),
                "rule_yes": rule_matches(transactions, self.yes_rules_),
                "rule_no": rule_matches(transactions, self.no_rules_),
            }
        )
        return per_row.groupby(config.ID_COL).agg(panel_rule_yes=("rule_yes", "mean"), panel_rule_no=("rule_no", "mean"))
