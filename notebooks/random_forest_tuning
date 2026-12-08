import json
from pathlib import Path

from scipy.sparse import vstack
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV
from scipy.stats import randint
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
from sklearn.metrics import classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]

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

x_train = tfidf.fit_transform(x_train)
x_val = tfidf.transform(x_val)
x_test = tfidf.transform(x_test)

param_distributions = {'n_estimators': [100, 200, 300], 'criterion': ['gini'],
                       'min_samples_leaf': [1, 2, 3], 'max_depth': [100, 200, 300], 'max_features': ['sqrt',0.02, 0.015, 0.03]}

x_combined = vstack([x_train, x_val])
y_combined = np.concatenate([y_train, y_val])
split = PredefinedSplit([-1] * len(y_train) + [0] * len(y_val))

rf = RandomForestClassifier(random_state=522)
random_forest = RandomizedSearchCV(n_jobs=-1, refit=False, random_state=522, estimator=rf, param_distributions=param_distributions, n_iter=10, cv=split, verbose=2, scoring='f1')
random_forest.fit(x_combined, y_combined)

print(random_forest.best_params_, random_forest.best_score_)

# Save all hyperparameter configurations and their validation F1 scores.
validation_trials = []

for i, params in enumerate(random_forest.cv_results_["params"]):
    validation_trials.append({
        "trial": i + 1,
        "hyperparameters": params,
        "validation_f1": float(random_forest.cv_results_["mean_test_score"][i]),
    })

# Save the selected parameters and all search results.
tuning_results = {
    "selected_hyperparameters": random_forest.best_params_,
    "best_validation_f1": float(random_forest.best_score_),
    "validation_trials": validation_trials,
}

metrics_dir = PROJECT_ROOT / "results" / "metrics"
metrics_dir.mkdir(parents=True, exist_ok=True)

(metrics_dir / "random_forest_tuning.json").write_text(
    json.dumps(tuning_results, indent=2) + "\n",
    encoding="utf-8"
)

print("Saved tuning results to results/metrics/random_forest_tuning.json")
