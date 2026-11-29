"""
Task 4 - Association rules between annotator demographics, words and labels.

Rules are mined at annotation level (one transaction per tweet x annotator) with
FP-growth (same rules as Apriori, faster). Because the minimum support is low
(0.001, about 20 annotations), the rules are also checked out of sample: mined on
80% of the tweets and their confidence measured on the other 20%.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.data import load_splits
from src.reporting import save_table, section
from src.rules import LABEL_YES, build_transactions, mine_label_rules


def readable(rules: pd.DataFrame) -> pd.DataFrame:
    """Rules as text, e.g. "age=18-22 & word=bitch => label=YES"."""
    out = rules.copy()
    out["rule"] = out["lhs"].apply(lambda items: " & ".join(sorted(items))) + " => " + out["rhs"]
    return out[["rule", "support", "confidence", "lift"]]


def holdout_confidence(rules: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    """Support count and confidence of each rule on transactions it was not mined on."""
    rows = []
    for lhs, rhs in zip(rules["lhs"], rules["rhs"]):
        if not lhs <= set(transactions.columns):
            rows.append({"holdout_matches": 0, "holdout_confidence": float("nan")})
            continue
        matched = transactions[list(lhs)].all(axis=1)
        rows.append({
            "holdout_matches": int(matched.sum()),
            "holdout_confidence": transactions.loc[matched, rhs].mean() if matched.any() else float("nan"),
        })
    return pd.DataFrame(rows, index=rules.index)


def main() -> None:
    train, _ = load_splits()

    # --- Rules on the full training set (descriptive) ---------------------
    transactions = build_transactions(train.annotations, train.tokens, include_label=True)
    rules = mine_label_rules(transactions)
    print(f"{len(transactions)} transactions, {transactions.shape[1]} items, {len(rules)} non-redundant rules")

    section("Top rules predicting YES")
    save_table(readable(rules[rules["rhs"] == LABEL_YES]).head(20), "task4_rules_yes")
    section("Top rules predicting NO")
    save_table(readable(rules[rules["rhs"] != LABEL_YES]).head(20), "task4_rules_no")

    # --- Do the rules hold on unseen tweets? --------------------------------
    section("Out-of-sample check (mined on 80% of tweets, tested on 20%)")
    fit_ids, holdout_ids = train_test_split(
        train.tweets.index, test_size=0.2, stratify=train.y, random_state=config.RANDOM_STATE
    )
    fit_part, holdout_part = train.subset(fit_ids), train.subset(holdout_ids)
    fit_rules = mine_label_rules(build_transactions(fit_part.annotations, fit_part.tokens, include_label=True))
    holdout = build_transactions(holdout_part.annotations, holdout_part.tokens, include_label=True)
    checked = readable(fit_rules).join(holdout_confidence(fit_rules, holdout))
    save_table(checked, "task4_rules_holdout_check")

    applicable = checked[checked["holdout_matches"] > 0]
    print(f"\n{len(applicable)} of {len(checked)} rules match at least one held-out annotation; "
          f"mean confidence {applicable['confidence'].mean():.2f} in-sample vs "
          f"{applicable['holdout_confidence'].mean():.2f} out of sample")


if __name__ == "__main__":
    main()
