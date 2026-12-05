"""Run the linear SVM baseline on the team's prepared training and validation files."""

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED = 522
TFIDF_SETTINGS = {"max_features": 50_000, "min_df": 2}
EXPECTED_ROWS = {"train": 70_000, "validation": 15_000, "test": 15_000}
FINGERPRINT_KEYS = ("sample_ids_sha256", "sample_id_labels_sha256")


@dataclass
class Split:
    comments: list
    labels: list
    sample_ids: list

    def summary(self):
        assignments = sorted(zip(self.sample_ids, self.labels))
        ids = "\n".join(sample_id for sample_id, _ in assignments)
        pairs = "\n".join(f"{sample_id}\t{label}" for sample_id, label in assignments)
        return {
            "rows": len(self.labels),
            "class_counts": {label: self.labels.count(label) for label in (0, 1)},
            "sample_ids_sha256": hashlib.sha256(ids.encode("utf-8")).hexdigest(),
            "sample_id_labels_sha256": hashlib.sha256(pairs.encode("utf-8")).hexdigest(),
        }


def read_split(path, *, verify_comment_ids=False):
    split = Split([], [], [])
    seen_ids = set()
    seen_text = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"comment", "label", "sample_id"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected comment, label, and sample_id columns")
        for row in reader:
            comment = row["comment"] or ""
            label = row["label"]
            sample_id = row["sample_id"] or ""
            normalized = " ".join(comment.split()).casefold()
            if label not in {"0", "1"} or not normalized or not sample_id.strip():
                raise ValueError(f"{path}:{reader.line_num}: invalid label, comment, or ID")
            if verify_comment_ids:
                expected_id = hashlib.sha256(comment.casefold().encode("utf-8")).hexdigest()
                if sample_id != expected_id:
                    raise ValueError(f"{path}:{reader.line_num}: sample_id does not match comment")
            if sample_id in seen_ids or normalized in seen_text:
                raise ValueError(f"{path}:{reader.line_num}: duplicate ID or normalized comment")
            seen_ids.add(sample_id)
            seen_text.add(normalized)
            split.comments.append(comment)
            split.labels.append(int(label))
            split.sample_ids.append(sample_id)

    if set(split.labels) != {0, 1}:
        raise ValueError(f"{path}: expected examples of both labels")
    return split


def load_development_splits(data_dir, *, verify_comment_ids=False):
    train = read_split(data_dir / "train.csv", verify_comment_ids=verify_comment_ids)
    validation = read_split(data_dir / "validation.csv", verify_comment_ids=verify_comment_ids)
    if not set(train.sample_ids).isdisjoint(validation.sample_ids):
        raise ValueError("Training and validation sample IDs overlap")
    train_text = {" ".join(comment.split()).casefold() for comment in train.comments}
    if any(" ".join(comment.split()).casefold() in train_text for comment in validation.comments):
        raise ValueError("Normalized comments overlap between training and validation")
    return train, validation


def evaluate(model, features, labels):
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    start = perf_counter()
    predictions = model.predict(features)
    prediction_seconds = perf_counter() - start
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, pos_label=1, zero_division=0),
        "recall": recall_score(labels, predictions, pos_label=1, zero_division=0),
        "f1": f1_score(labels, predictions, pos_label=1, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "prediction_seconds": prediction_seconds,
    }


def git_metadata():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return {}
    return {"commit": commit, "dirty": bool(status.strip())}


def verify_reference(split_summaries, reference):
    for name, actual in split_summaries.items():
        expected = reference[name]
        for key in FINGERPRINT_KEYS:
            if key not in expected:
                raise ValueError(f"{name}: shared reference is missing {key}")
            if actual[key] != expected[key]:
                raise ValueError(f"{name}: {key} does not match the shared reference")
    for name, actual in split_summaries.items():
        per_class = EXPECTED_ROWS[name] // 2
        if actual["class_counts"] != {0: per_class, 1: per_class}:
            raise ValueError(f"{name}: official split requires {per_class:,} examples per class")


def run_validation(data_dir, strength=1.0, max_iter=10_000, *, reference=None, development=False):
    import sklearn
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    start = perf_counter()
    if (reference is None) != development:
        raise ValueError("Choose a shared reference or explicitly enable development mode")
    train, validation = load_development_splits(data_dir, verify_comment_ids=not development)
    split_summaries = {"train": train.summary(), "validation": validation.summary()}
    if reference is not None:
        verify_reference(split_summaries, reference)

    vectorizer = TfidfVectorizer(**TFIDF_SETTINGS)
    vector_start = perf_counter()
    vectorizer.fit(train.comments)
    tfidf_fit_seconds = perf_counter() - vector_start
    vector_start = perf_counter()
    train_features = vectorizer.transform(train.comments)
    train_transform_seconds = perf_counter() - vector_start
    vector_start = perf_counter()
    validation_features = vectorizer.transform(validation.comments)
    validation_transform_seconds = perf_counter() - vector_start

    model = LinearSVC(
        C=strength,
        penalty="l2",
        loss="squared_hinge",
        class_weight=None,
        dual=True,
        random_state=SEED,
        max_iter=max_iter,
    )
    fit_start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(train_features, train.labels)
    fit_seconds = perf_counter() - fit_start
    convergence_warnings = []
    for warning in caught:
        if issubclass(warning.category, ConvergenceWarning):
            convergence_warnings.append(str(warning.message))
        warnings.showwarning(
            warning.message, warning.category, warning.filename, warning.lineno
        )

    training_metrics = evaluate(model, train_features, train.labels)
    validation_metrics = evaluate(model, validation_features, validation.labels)
    tfidf_parameters = vectorizer.get_params()
    tfidf_parameters["dtype"] = vectorizer.dtype.__name__
    return {
        "mode": "validation",
        "dataset_verification": "unverified_development" if development else "verified",
        "data_dir": str(data_dir.resolve().relative_to(PROJECT_ROOT))
        if data_dir.resolve().is_relative_to(PROJECT_ROOT)
        else str(data_dir.resolve()),
        "verified_fingerprints": {
            name: [] if development else list(FINGERPRINT_KEYS) for name in split_summaries
        },
        "training": {**split_summaries["train"], **training_metrics},
        "validation": {**split_summaries["validation"], **validation_metrics},
        "training_minus_validation": {
            metric: training_metrics[metric] - validation_metrics[metric]
            for metric in ("accuracy", "precision", "recall", "f1")
        },
        "tfidf": {
            "parameters": tfidf_parameters,
            "features": train_features.shape[1],
            "training_nonzero": train_features.nnz,
            "validation_nonzero": validation_features.nnz,
            "fit_seconds": tfidf_fit_seconds,
            "training_transform_seconds": train_transform_seconds,
            "validation_transform_seconds": validation_transform_seconds,
        },
        "classifier": {
            "parameters": model.get_params(),
            "fit_seconds": fit_seconds,
            "iterations": int(model.n_iter_),
            "converged": not convergence_warnings,
            "convergence_warnings": convergence_warnings,
        },
        "elapsed_seconds": perf_counter() - start,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "operating_system": platform.platform(),
            "architecture": platform.machine(),
        },
        "git": git_metadata(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=10_000)
    dataset = parser.add_mutually_exclusive_group(required=True)
    dataset.add_argument("--reference", type=Path, help="Metrics JSON with both shared fingerprints")
    dataset.add_argument("--development", action="store_true", help="Use unverified development data")
    args = parser.parse_args()
    if not math.isfinite(args.c) or args.c <= 0 or args.max_iter < 1:
        parser.error("--c must be finite and positive, and --max-iter must be positive")

    try:
        reference = (
            json.loads(args.reference.read_text(encoding="utf-8"))["splits"]
            if args.reference else None
        )
        result = run_validation(
            args.data_dir, args.c, args.max_iter, reference=reference, development=args.development
        )
    except (KeyError, ModuleNotFoundError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
    return 0 if result["classifier"]["converged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
