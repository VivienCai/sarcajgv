import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
import time
import json
import platform
from pathlib import Path
from svm_experiments import read_split, verify_reference, git_metadata
from sklearn.metrics import confusion_matrix, f1_score
import os

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")
test = pd.read_csv("data/processed/test.csv")

tfidf = TfidfVectorizer(max_features=50000, min_df=2)

x_train = train["comment"]
x_val = val["comment"]
x_test = test["comment"]

y_train = train["label"]
y_val = val["label"]
y_test = test["label"]

start = time.time()
x_train = tfidf.fit_transform(x_train)
tfidf_fit_time = time.time() - start

x_val = tfidf.transform(x_val)
x_test = tfidf.transform(x_test)

print("TF-IDF Training time: ", tfidf_fit_time)

train_split = read_split(Path("data/processed/train.csv"), verify_comment_ids=True)
val_split = read_split(Path("data/processed/validation.csv"), verify_comment_ids=True)
test_split = read_split(Path("data/processed/test.csv"), verify_comment_ids=True)

split_summaries = {
    "train": train_split.summary(),
    "validation": val_split.summary(),
    "test": test_split.summary()
}

# These parameters were chosen based on randomized search results
rf = RandomForestClassifier(n_jobs=-1, n_estimators=200, criterion='gini',min_samples_leaf=3, max_depth=300, max_features='sqrt', random_state=522)

start = time.time()
rf.fit(x_train, y_train)
training_time = time.time() - start

training_accuracy = rf.score(x_train, y_train)

validation_predictions = rf.predict(x_val)
validation_f1 = f1_score(y_val, validation_predictions)

rf_predictions = rf.predict(x_test)
test_accuracy = rf.score(x_test, y_test)

print(classification_report(y_test, rf_predictions, digits=4))
print("Training accuracy: ", training_accuracy)
print("Test accuracy: ", test_accuracy)
print("Training time: ", training_time)

with open("results/metrics/logistic_regression.json", "r") as f:
    reference_metrics = json.load(f)

verify_reference(split_summaries, reference_metrics["splits"])

training_predictions = rf.predict(x_train)

training_metrics = classification_report(y_train, training_predictions, output_dict=True)
test_metrics = classification_report(y_test, rf_predictions, output_dict=True)

Path("data/processed/random_forest_predictions").mkdir(parents=True, exist_ok=True)

pd.DataFrame({
    "sample_id": test["sample_id"],
    "label": y_test,
    "prediction": rf_predictions
}).to_csv("data/processed/random_forest_predictions/test.csv", index=False)

results = {
    "selected_hyperparameters": rf.get_params(),
    "splits": split_summaries,
    "validation_f1": validation_f1,
    "training": {
        "accuracy": accuracy_score(y_train, training_predictions),
        "classification_report": training_metrics
    },
    "test": {
        "accuracy": accuracy_score(y_test, rf_predictions),
        "classification_report": test_metrics,
        "confusion_matrix": confusion_matrix(y_test, rf_predictions, labels=[0, 1]).tolist()
    },
    "timing": {
        "tfidf_fit_seconds": tfidf_fit_time,
        "training_seconds": training_time
    },
    "environment": {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "cpu": platform.processor(),
        "machine": platform.machine(),
        "logical_cpu_cores": os.cpu_count(),
        "n_jobs": -1
    },
    "git": git_metadata()
}

Path("results/metrics").mkdir(parents=True, exist_ok=True)
with open("results/metrics/random_forest_tuning.json", "r") as f:
    tuning_results = json.load(f)
results["validation_trials"] = tuning_results["validation_trials"]
with open("results/metrics/random_forest.json", "w") as f:
    json.dump(results, f, indent=4, default=str)