"""Select linear SVM regularization on validation F1 and score the held-out split."""

import argparse
import csv
import json
import platform
import warnings
from pathlib import Path
from time import perf_counter

import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from svm_experiments import (
    PROJECT_ROOT,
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


def export_predictions(path, model, features, split):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("sample_id", "label", "prediction", "decision_score"))
        writer.writerows(zip(
            split.sample_ids, split.labels, model.predict(features),
            model.decision_function(features),
        ))


def run(data_dir, reference, predictions_dir, cpu):
    train, validation = load_development_splits(data_dir, verify_comment_ids=True)
    summaries = {"train": train.summary(), "validation": validation.summary()}
    verify_reference(summaries, reference)

    vectorizer = TfidfVectorizer(**TFIDF_SETTINGS)
    start = perf_counter()
    vectorizer.fit(train.comments)
    tfidf_fit_seconds = perf_counter() - start
    start = perf_counter()
    train_features = vectorizer.transform(train.comments)
    tfidf_training_transform_seconds = perf_counter() - start
    validation_features = vectorizer.transform(validation.comments)

    trials = []
    best = None
    selected_model = None
    for strength in C_VALUES:
        start = perf_counter()
        model = fit_model(train_features, train.labels, strength)
        fit_seconds = perf_counter() - start
        metrics = evaluate(model, validation_features, validation.labels)
        trial = {"c": strength, "iterations": int(model.n_iter_), "fit_seconds": fit_seconds, **metrics}
        trials.append(trial)
        if best is None or trial["f1"] > best["f1"]:
            best, selected_model = trial, model

    test = read_split(data_dir / "test.csv", verify_comment_ids=True)
    test_summary = test.summary()
    verify_reference({"test": test_summary}, reference)
    comments = train.comments + validation.comments
    development_text = {" ".join(comment.split()).casefold() for comment in comments}
    if any(" ".join(comment.split()).casefold() in development_text for comment in test.comments):
        raise ValueError("Normalized comments overlap with the held-out split")

    test_features = vectorizer.transform(test.comments)
    test_metrics = evaluate(selected_model, test_features, test.labels)
    training_metrics = evaluate(selected_model, train_features, train.labels)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    export_predictions(predictions_dir / "validation.csv", selected_model, validation_features, validation)
    export_predictions(predictions_dir / "test.csv", selected_model, test_features, test)

    refit_vectorizer = TfidfVectorizer(**TFIDF_SETTINGS)
    refit_features = refit_vectorizer.fit_transform(comments)
    refit_labels = train.labels + validation.labels
    refit_model = fit_model(refit_features, refit_labels, best["c"])
    refit_test_features = refit_vectorizer.transform(test.comments)

    return {
        "selection_metric": "validation sarcasm F1, ties broken by smaller C",
        "splits_verified_against_reference": {**summaries, "test": test_summary},
        "validation_trials": trials,
        "selected_c": best["c"],
        "training": {**summaries["train"], **training_metrics},
        "test": {**test_summary, **test_metrics},
        "timing": {
            "cpu": cpu,
            "scope": (
                "Wall-clock seconds. Classifier fit starts with prepared sparse training features. "
                "Selected training total includes TF-IDF fit, training transform, and selected "
                "classifier fit. It excludes validation transforms, sweep overhead, evaluation, and I/O."
            ),
            "tfidf_fit_seconds": tfidf_fit_seconds,
            "tfidf_training_transform_seconds": tfidf_training_transform_seconds,
            "selected_classifier_fit_seconds": best["fit_seconds"],
            "selected_training_total_seconds": (
                tfidf_fit_seconds + tfidf_training_transform_seconds + best["fit_seconds"]
            ),
        },
        "supplementary_train_validation_refit": {
            "training_rows": len(refit_labels),
            "features": refit_features.shape[1],
            "iterations": int(refit_model.n_iter_),
            "test": evaluate(refit_model, refit_test_features, test.labels),
        },
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "git": git_metadata(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--predictions-dir", type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "svm_predictions",
    )
    parser.add_argument("--cpu", default=platform.processor() or platform.machine(),
                        help="CPU model to record with wall-clock timings")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))["splits"]
    result = run(args.data_dir, reference, args.predictions_dir, args.cpu)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
