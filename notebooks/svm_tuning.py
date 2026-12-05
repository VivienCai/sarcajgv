"""Select linear SVM regularization on validation F1 and score the held-out split."""

import argparse
import json
from pathlib import Path
import warnings

import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from svm_experiments import (
    SEED,
    TFIDF_SETTINGS,
    evaluate,
    git_metadata,
    load_development_splits,
    read_split,
    verify_reference,
)


C_VALUES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10)


def fit_model(features, labels, strength):
    model = LinearSVC(C=strength, dual=True, random_state=SEED, max_iter=10_000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(features, labels)
    return model


def run(data_dir, reference):
    train, validation = load_development_splits(data_dir, verify_comment_ids=True)
    summaries = {"train": train.summary(), "validation": validation.summary()}
    verify_reference(summaries, reference)

    vectorizer = TfidfVectorizer(**TFIDF_SETTINGS)
    train_features = vectorizer.fit_transform(train.comments)
    validation_features = vectorizer.transform(validation.comments)
    trials = []
    for strength in C_VALUES:
        model = fit_model(train_features, train.labels, strength)
        metrics = evaluate(model, validation_features, validation.labels)
        trials.append({"c": strength, "iterations": int(model.n_iter_), **metrics})
    best = max(trials, key=lambda trial: (trial["f1"], -trial["c"]))

    comments = train.comments + validation.comments
    labels = train.labels + validation.labels
    refit_features = vectorizer.fit_transform(comments)
    model = fit_model(refit_features, labels, best["c"])

    test = read_split(data_dir / "test.csv", verify_comment_ids=True)
    test_summary = test.summary()
    verify_reference({"test": test_summary}, reference)
    development_text = {" ".join(comment.split()).casefold() for comment in comments}
    if any(" ".join(comment.split()).casefold() in development_text for comment in test.comments):
        raise ValueError("Normalized comments overlap with the held-out split")

    return {
        "selection_metric": "validation sarcasm F1, ties broken by smaller C",
        "splits_verified_against_reference": summaries,
        "validation_trials": trials,
        "selected_c": best["c"],
        "refit": {
            "rows": len(labels),
            "features": refit_features.shape[1],
            "iterations": int(model.n_iter_),
        },
        "test": {
            **test_summary,
            **evaluate(model, vectorizer.transform(test.comments), test.labels),
        },
        "scikit_learn": sklearn.__version__,
        "git": git_metadata(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))["splits"]
    result = run(args.data_dir, reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
