# Linear SVM baseline

This experiment predicts whether a Reddit comment is sarcastic using the comment text alone. The positive class is label 1. It uses the same word-unigram TF-IDF settings as logistic regression, with a 50,000-feature limit and a minimum document frequency of two. Vocabulary and IDF are learned from training comments. The feature matrices remain sparse.

The linear SVM scores an input with \(f(x)=w^Tx+b\). The decision boundary is where the score is zero. The baseline uses L2 regularization and squared hinge loss. With labels expressed as −1 and +1, a simplified objective is \(\frac12\lVert w\rVert^2+C\sum_i\max(0,1-y_i f(x_i))^2\). Smaller \(C\) puts more weight on keeping coefficients small relative to the penalty for margin violations. The solver's treatment of the intercept can differ from this simplified objective. TF-IDF captures word usage and cannot directly represent word order or conversational intent.

## Reproduce the validation run

Use the team's prepared `train.csv` and `validation.csv` under `data/processed/`. If those files are unavailable, obtain the balanced SARC source and follow [the shared preprocessing notebook](00_data_preprocessing.ipynb) at revision `0d1d0cf`, with seed 522 and subset size 100,000. The validation runner opens only the training and validation CSVs.

Official validation requires both the sample ID and ID–label fingerprints, checks that each ID matches the hash of its comment, and requires 35,000 examples per class in training and 7,500 per class in validation. The command below downloads the pinned label-aware reference from PR #5. Jennifer confirmed its label fingerprints against her original CSVs. [Fingerprint confirmation](https://github.com/VivienCai/sarcajgv/pull/5#pullrequestreview-6175399825)

Run from the repository root with Python 3.9 or another interpreter compatible with the pinned dependency.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-logistic-regression.txt
.venv/bin/python -B -m unittest discover -s tests -p test_svm_experiments.py -v
mkdir -p data/processed
curl -fsSL https://raw.githubusercontent.com/VivienCai/sarcajgv/00f5347a47e388199a77665c4cfe18b1ca4c1c17/results/metrics/logistic_regression.json \
  -o data/processed/svm_reference.json
.venv/bin/python -B notebooks/svm_experiments.py --c 1 \
  --reference data/processed/svm_reference.json \
  --output results/metrics/svm/baseline.json
```

For synthetic fixtures or local debugging, pass `--development` in place of `--reference`. The metrics mark runs in this mode as unverified.

## Baseline results

| Split | Rows | Accuracy | Sarcasm precision | Sarcasm recall | Sarcasm F1 |
|---|---:|---:|---:|---:|---:|
| Train | 70,000 | 79.22% | 80.15% | 77.68% | 78.89% |
| Validation | 15,000 | 66.33% | 66.81% | 64.91% | 65.85% |

Both splits are 50% sarcastic. The saved run verified both ID membership and ID-to-label assignments against the team references. The model converged in 54 iterations with 19,441 TF-IDF features. The 13.05 percentage-point train–validation F1 gap motivates tuning regularization. Logistic regression's validation F1 was 66.46% on this split, 0.61 percentage points higher than this initial SVM.

See [baseline.json](../results/metrics/svm/baseline.json) for fingerprints, configuration, confusion matrices, and timings.

## Regularization tuning and held-out results

The sweep tested nine values of `C` from 0.001 to 10. The highest validation sarcasm F1 was 66.40% at `C=0.3`, up 0.55 percentage points from the `C=1` baseline. The primary result uses the same 70,000-comment training split as logistic regression and LSTM. Its training accuracy was 77.30%.

| Model | Training rows | Test accuracy | Sarcasm precision | Sarcasm recall | Sarcasm F1 |
|---|---:|---:|---:|---:|---:|
| Primary SVM | 70,000 | 66.23% | 67.18% | 63.48% | 65.28% |
| Supplementary train + validation refit | 85,000 | 66.76% | 67.70% | 64.09% | 65.85% |

On an Apple M5 CPU, the primary model took 0.517 s to train, including 0.230 s for TF-IDF fitting, 0.224 s to transform the training comments, and 0.063 s to fit the selected classifier. These wall-clock timings exclude the rest of the sweep, validation transforms, evaluation, and file I/O. The metrics JSON records classifier fit time for every `C`.

Regenerate all three split CSVs with the pinned preprocessing notebook described above. The runner verifies all three splits against the sample ID and ID–label fingerprints in the committed logistic regression metrics. It also checks for cross-split overlap. The test fingerprints and full sweep are recorded in [tuning.json](../results/metrics/svm/tuning.json).

```sh
.venv/bin/python -B notebooks/svm_tuning.py \
  --data-dir data/processed \
  --reference results/metrics/logistic_regression.json \
  --output results/metrics/svm/tuning.json \
  --cpu "Your CPU model"
```

The runner writes the primary model’s `validation.csv` and `test.csv` under the ignored `data/processed/svm_predictions/` directory. Join on `sample_id` for error analysis. Each row contains the true `label`, predicted class, and signed `decision_score` from `LinearSVC.decision_function`. Scores above zero favor label 1.
