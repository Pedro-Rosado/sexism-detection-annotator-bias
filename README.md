# Sexism Detection and Annotator Bias in Tweets (EXIST 2025)

A sexism classifier for English tweets, plus an analysis of how the people who label the data shape the labels. Built on the [EXIST 2025](http://nlp.uned.es/exist2025/) dataset (task 1.1: is the tweet sexist, YES/NO), where every tweet is labelled by 6 annotators along with their gender, age, ethnicity, education and country.

Originally a university group project in R. I rewrote it in Python, fixed several methodological problems (listed at the end), and extended it with stronger text baselines and soft-label training.

## Key findings

**1. Standard text representations beat hand-crafted features by a wide margin.** The original design used 32 keyness-selected n-grams plus sentiment and emotion features. A plain TF-IDF logistic regression and, above all, off-the-shelf sentence embeddings do clearly better. In CV the gap (0.79 → 0.87 AUC) is about four times the fold-to-fold spread. On the 120-tweet dev set the intervals overlap, because dev is small.

![Model comparison](docs/figures/model_comparison.png)

| Model | CV AUC | Dev AUC [95% CI] | Dev F1 [95% CI] |
|---|---|---|---|
| Hand-picked features (XGBoost) | 0.788 ± 0.022 | 0.806 [0.713, 0.888] | 0.701 [0.584, 0.800] |
| TF-IDF uni+bigrams (logistic) | 0.843 ± 0.021 | 0.845 [0.764, 0.917] | 0.752 [0.653, 0.833] |
| Sentence embeddings (logistic) | 0.867 ± 0.014 | 0.869 [0.801, 0.930] | 0.763 [0.673, 0.841] |

**2. Demographics barely explain labelling behaviour.** Row-level chi-squared tests (the textbook approach) flag age, education, ethnicity and country as significant. Once each annotator counts once, **only age holds**: 18–22-year-olds label sexism less often than their co-annotators on the same tweets. All demographics together explain about 11% of the variance in annotator leniency.

![Leniency by age](docs/figures/leniency_by_age.png)

**3. Annotators split into two stable behavioural profiles**: strict (228 annotators, 33% YES) and lenient (120 annotators, 59% YES). Bootstrap stability ARI is 0.96, and agreement with Ward clustering is 0.76.

![Annotator clusters](docs/figures/annotator_clusters.png)

**4. Individual decisions are predictable, but not from collaborative filtering.** User-based CF predicts hidden labels with AUC 0.83, the same as a two-line baseline (the tweet's mean plus the annotator's leniency). Neither can be used on dev/test, where 50 of the 54 annotators are new.

**5. Annotator features do not help the classifier, and the reason is structural.** Adding panel composition and association rules moves CV AUC from 0.788 to 0.792, and dev AUC by +0.015 [−0.03, +0.06]. Behaviour cannot be observed for new annotators, so it has to be predicted from demographics. Per annotator, that prediction ranges from 0.09 to 0.71. But averaged over a 6-person panel, it barely varies between tweets (standard deviation 0.04): there is little left for the model to use.

**6. Soft labels cost nothing, but gain little.** Training on the share of YES votes instead of the majority label keeps AUC and F1 unchanged. It improves cross-entropy against the vote share in CV (0.575 → 0.553 for embeddings), but the dev difference is within noise. Predictions do track disagreement, compressed towards the middle: unanimous-YES tweets get about 0.64 on average.

![Predictions vs disagreement](docs/figures/prediction_vs_disagreement.png)

**In short:** the text representation matters far more than anything about the annotators. Who annotates matters at the individual level, but a 6-person majority averages most of it out, and demographics are a weak proxy for behaviour.

## Project structure

```
├── src/
│   ├── config.py        # paths, stopwords, thresholds, rule and model parameters
│   ├── data.py          # loading, column harmonization, majority vote (one tie rule)
│   ├── text.py          # cleaning, lemmatization, keyness n-gram selection
│   ├── emotions.py      # VADER sentiment + NRC emotion counts and composites
│   ├── annotators.py    # annotator behaviour, behavioural clusters, panel features
│   ├── rules.py         # association rules (FP-growth) and rule-match features
│   ├── features.py      # tweet feature builder, fitted on train and applied anywhere
│   ├── modelling.py     # candidate models, tweet-level CV, final fits
│   ├── textmodels.py    # TF-IDF / sentence-embedding logistic models, hard or soft labels
│   ├── evaluation.py    # metrics, tuned threshold, bootstrap and paired-bootstrap intervals
│   └── reporting.py     # printing and saving tables and figures
├── task1_baseline.py             # 4 models on hand-picked features, compared by CV
├── task2_annotator_behaviour.py  # demographics vs labelling, at annotator level
├── task3_clustering.py           # behaviour clusters: choice of k, stability, profiles
├── task4_apriori.py              # rules, with an out-of-sample check
├── task5_recommendation.py       # collaborative filtering vs simple baselines
├── task6_improve_classifier.py   # do annotator features help? (with leakage demo)
├── extension1_text_baselines.py  # TF-IDF and sentence embeddings vs hand-picked features
├── extension2_soft_labels.py     # training on the YES share; picks the final model
├── predict_test.py               # final predictions for the unlabelled test set
├── make_figures.py               # README figures -> docs/figures/
├── run_all.py
└── requirements.txt
```

## Running it

1. Get the data. The EXIST 2025 files are distributed by the organisers and are not included here. Put `EXIST2025_train.csv`, `EXIST2025_dev_labeled.csv` and `EXIST_test_nolabel.csv` in `data/`.
2. Download the [NRC Emotion Lexicon](https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm) and put `NRC-Emotion-Lexicon-Wordlevel-v0.92.txt` in `data/`.
3. Install and run:
   ```
   pip install -r requirements.txt
   python run_all.py
   ```
   Tables (CSV) go to `outputs/` and figures to `docs/figures/`. The full run takes about 8 minutes on a CPU. The first run downloads the sentence-embedding model (`all-mpnet-base-v2`, about 400 MB); embeddings are then cached in `outputs/`. Each script can also be run on its own. Run task 3 before task 6 (it chooses the number of clusters), and extension 2 before `predict_test.py` (it chooses the final model).

## Method notes

- **Unit of analysis.** Models are trained and evaluated per tweet, against the majority label (a 3–3 tie counts as YES, consistently everywhere). The share of YES votes is kept as a soft label.
- **No label leakage in evaluation.** Everything that uses labels (n-gram selection, behavioural clusters, association rules, decision thresholds, regularization strength) is learned inside the CV folds or from out-of-fold predictions. The dev set is used once, for the final evaluation.
- **Decision threshold.** Chosen to maximize F1 on out-of-fold predictions. The default 0.5 left the baseline's recall at about 0.58.
- **Leniency.** An annotator's own label minus the mean label of their co-annotators on the same tweets. This removes the effect of which tweets each person happened to see.
- **Soft-label training.** Each tweet is used twice, as a YES row weighted by its YES share and a NO row weighted by the rest. This is equivalent to minimizing cross-entropy against the vote share.
- **Uncertainty.** The dev set has 120 tweets, so every dev metric has a 95% bootstrap interval, and models are compared with a paired bootstrap on the same tweets.
- **Not done (yet).** Fine-tuning a transformer on the tweets. The embeddings here are used frozen, so 0.87 AUC is a floor for what modern NLP reaches on this data, not a ceiling.

## Changes from the original R version

| Original | Problem | Fix |
|---|---|---|
| Association rules mined on all training data, then used as features in CV on the same data | Label leakage into the CV scores | Rules are mined inside each fold and cross-fitted for training rows. Task 6 reproduces the old design for comparison; the inflation turned out small (+0.002 AUC). |
| k-means refitted on the test annotators, with different features | Cluster ids were arbitrary, so the feature meant something different in train and test | Clusters are ordered by leniency and transferred to new annotators through a demographics model |
| Clusters built from age and education | The task asks for clusters by labelling behaviour | Clustering on YES rate, leniency and agreement, with k chosen by silhouette and a stability check |
| Ties broken as YES in task 1 and as NO in task 6 | 12% of training tweets had different labels in the baseline and the "improved" model | One majority-vote rule everywhere |
| Final model evaluated per annotation (720 rows); baseline evaluated per tweet (120) | Different targets, so the scores were not comparable | Everything evaluated per tweet |
| Chi-squared and logistic regression on 19,560 annotations | Pseudo-replication: p-values far too small | Annotator-level tests and a multivariable model of leniency |
| CF scores computed but never used, and no baseline | No evidence that CF added anything | Compared with simple baselines; explained why it cannot be used on new annotators |
| Rules matched words appearing exactly once | Tweets that repeat a word were missed | Presence test (at least once), on lemmatized tokens |
| Fixed 0.5 threshold | Low recall | Threshold tuned on out-of-fold predictions |
| No reference text model | No way to judge whether 0.80 AUC was good | TF-IDF and sentence-embedding baselines (extension 1) |
| No random seeds before model training | Results not reproducible | A seed for every random step |
| "sexual" and "tit" removed as stopwords | Likely informative words in a sexism task | Kept |

Tool substitutions: quanteda becomes the NLTK TweetTokenizer plus custom keyness, textstem becomes simplemma, syuzhet sentiment becomes VADER, caret becomes scikit-learn and XGBoost, and arules becomes mlxtend.
