from scipy.sparse import vstack
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV
from scipy.stats import randint
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
from sklearn.metrics import classification_report
import time

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")
test = pd.read_csv("data/processed/test.csv")

tfidf = TfidfVectorizer(max_features=10000)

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

rf = RandomForestClassifier(n_estimators=200, criterion='gini',min_samples_leaf=2, 
                            max_depth=300, max_features='sqrt', random_state=522)
# random_forest = RandomizedSearchCV(estimator=rf, param_distributions=param_distributions, n_iter=10, cv=split, verbose=2, scoring='f1')

# These parameters were chosen based on randomized search results
selected_parameters = {'n_estimators': 200, 'criterion': 'gini','min_samples_leaf': 2, 'max_depth': 300, 'max_features': 'sqrt'}

start = time.time()
rf.fit(x_combined, y_combined)
training_time = time.time() - start

training_accuracy = rf.score(x_combined, y_combined)

rf_predictions = rf.predict(x_test)
test_accuracy = rf.score(x_test, y_test)

# print(random_forest.best_params_, random_forest.best_score_)

print(classification_report(y_test, rf_predictions, digits=4))
print("Training accuracy: ", training_accuracy)
print("Test accuracy: ", test_accuracy)
print("Training time: ", training_time)