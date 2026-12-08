# SARCAJGV — SYDE 522 Final Project

A Comparative Evaluation of Sarcasm Detection Models on Reddit

Alena Wang, Gabriel Long, Jennifer Lin, Vivien Cai  
University of Waterloo, Fall 2026

We compare logistic regression, linear SVM, random forest and LSTM on the same balanced subset of the Self-Annotated Reddit Corpus (SARC). The task is binary classification using only the target comment.

## Saved test results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 67.21% | 68.45% | 63.84% | 66.06% |
| Linear SVM | 66.23% | 67.18% | 63.48% | 65.28% |
| Random forest | 66.53% | 67.21% | 64.56% | 65.86% |
| LSTM | 69.02% | 71.92% | 62.40% | 66.82% |

Precision, recall and F1 are for the sarcastic class (label 1). These are results from a single split and seed, not evidence of statistically significant differences. Recorded training times in the metrics are not a controlled speed comparison.

## Setup

Run commands from the repository root. The raw and processed datasets are not included in the repository; follow [data/README.md](data/README.md) to obtain the data.

For preprocessing, logistic regression and SVM, create a baseline environment using a Python version compatible with scikit-learn 1.6.1 (e.g. Python 3.12):

```sh
python3.12 -m venv .venv-baseline
source .venv-baseline/bin/activate
python -m pip install -r requirements-logistic-regression.txt
python -m pip install jupyter pandas
```

For LSTM, use a separate Python 3.12 environment with the pinned [requirements.txt](requirements.txt). The pinned stack was recorded on Apple Silicon; see the [LSTM guide](docs/lstm.md) for local and Colab setup. On Windows, use the equivalent virtual environment activation command.

## Reproduce the experiments

1. **Preprocessing:** Open [00_data_preprocessing.ipynb](notebooks/00_data_preprocessing.ipynb) in Jupyter and run all cells with seed 522 and subset size 100,000. This generates 70,000 training, 15,000 validation and 15,000 test comments, balanced within each split.
2. **Logistic regression:** Run [01_logistic_regression.ipynb](notebooks/01_logistic_regression.ipynb) in the baseline environment. It selects C using validation F1 and exports the split fingerprints and results. The committed [logistic regression metrics](results/metrics/logistic_regression.json) provide the shared reference.
3. **Linear SVM:** In the baseline environment, run the tuning command below. See [SVM.md](notebooks/SVM.md) for the baseline and additional details.
4. **Random forest:** With pandas and the baseline scikit-learn dependencies installed, run the two random forest scripts below in order. The final script uses the selected configuration from the recorded experiment.
5. **LSTM:** Follow [docs/lstm.md](docs/lstm.md) and run [04_lstm.ipynb](notebooks/04_lstm.ipynb). The notebook defaults to smoke-test mode. For the full local experiment, set `SMOKE_TEST = False` and `ALLOW_FULL_CPU = True` with the verified split files and official reference metrics.

The following commands assume the baseline environment is active and all three processed CSVs exist.

```sh
python notebooks/svm_tuning.py --data-dir data/processed \
  --reference results/metrics/logistic_regression.json \
  --output results/metrics/svm/tuning.json --cpu "Your CPU model"

python notebooks/random_forest_tuning.py
python notebooks/random_forest.py
```

Keep a copy of the committed results before rerunning: these commands and notebooks can overwrite metrics or figures. Compare regenerated split fingerprints against the original committed logistic regression reference. Exact runtimes and some model results may vary by environment.

## Results and tests

- [results/metrics/](results/metrics/) — saved experiment results, validation sweeps and confusion matrices.
- [results/figures/](results/figures/) — saved plots.
- [Traditional model tuning figure](results/figures/traditional_hyperparameter_tuning.svg) — regenerate with `python scripts/plot_traditional_tuning.py`.
- [tests/](tests/) — SVM experiment and LSTM fingerprint tests. Run the SVM tests in the baseline environment and the LSTM fingerprint tests with the LSTM dependencies installed:

```sh
python -m unittest discover -s tests -p test_svm_experiments.py -v
python -m unittest discover -s tests -p test_lstm_fingerprints.py -v
```
