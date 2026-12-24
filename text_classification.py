"""
Text representation + ML classification  (NLP assignment 3)
===========================================================

Compares Bag-of-Words vs TF-IDF, unigrams vs bigrams, across several classifiers
(Multinomial Naive Bayes, Logistic Regression, Linear SVM) on a sentiment task.

The real assignment uses the 50k IMDB reviews. To keep the repo offline and
fast, this builds a small, reproducible sentiment dataset from positive/negative
templates; the pipeline (vectorize -> classify -> evaluate) is exactly the same
one you'd point at IMDB by swapping in `pandas.read_csv(...)`.

Run:  python nlp/text_classification.py
"""

from __future__ import annotations

import itertools
import random

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

POSITIVE = ["excellent", "amazing", "wonderful", "fantastic", "great",
            "brilliant", "superb", "delightful", "outstanding", "loved"]
NEGATIVE = ["terrible", "awful", "horrible", "boring", "disappointing",
            "bad", "dreadful", "poor", "worst", "hated"]
SUBJECTS = ["movie", "film", "story", "acting", "plot", "script",
            "soundtrack", "ending"]
TEMPLATES = ["the {s} was {a}", "a truly {a} {s}", "what a {a} {s}",
             "i found the {s} {a}", "an absolutely {a} {s}"]


def build_dataset() -> tuple[list[str], list[int]]:
    """Deterministic: ~800 short reviews, balanced positive/negative."""
    rows = []
    for adj_list, label in ((POSITIVE, 1), (NEGATIVE, 0)):
        for adj, subj, tmpl in itertools.product(adj_list, SUBJECTS, TEMPLATES):
            rows.append((tmpl.format(a=adj, s=subj), label))
    # Shuffle so each sentiment word is spread across CV folds (otherwise a
    # word held out in a fold is out-of-vocabulary and the model can't use it).
    random.Random(42).shuffle(rows)
    texts = [t for t, _ in rows]
    labels = [y for _, y in rows]
    return texts, labels


def evaluate(vectorizer, classifier, ngram=(1, 1), cv=5) -> float:
    X, y = build_dataset()
    pipe = Pipeline([
        ("vec", vectorizer.set_params(ngram_range=ngram)),
        ("clf", classifier),
    ])
    return float(cross_val_score(pipe, X, y, cv=cv).mean())


def run_all() -> dict[str, float]:
    results = {}
    configs = {
        "BoW": CountVectorizer,
        "TF-IDF": TfidfVectorizer,
    }
    classifiers = {
        "NaiveBayes": MultinomialNB(),
        "LogReg": LogisticRegression(max_iter=1000),
        "LinearSVM": LinearSVC(),
    }
    for vec_name, vec_cls in configs.items():
        for clf_name, clf in classifiers.items():
            for ngram, ng_name in (((1, 1), "uni"), ((1, 2), "uni+bi")):
                # a fresh classifier each time so state doesn't leak
                clf_fresh = clf.__class__(**clf.get_params())
                acc = evaluate(vec_cls(), clf_fresh, ngram=ngram)
                results[f"{vec_name}/{clf_name}/{ng_name}"] = acc
    return results


def main() -> None:
    print(f"{'config':32s} 5-fold accuracy")
    for name, acc in run_all().items():
        print(f"  {name:30s} {acc:.3f}")


if __name__ == "__main__":
    main()
