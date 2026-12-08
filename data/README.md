# Dataset

This project uses the balanced training CSV from the Self-Annotated Reddit Corpus (SARC), described by Khodak, Saunshi and Vodrahalli (2018).

- Dataset: [Sarcasm on Reddit (Kaggle)](https://www.kaggle.com/datasets/danofer/sarcasm)
- Paper: [A Large Self-Annotated Corpus for Sarcasm](https://aclanthology.org/L18-1102/)
- Alternative: [Pinned CSV mirror used to regenerate the matching splits](https://huggingface.co/datasets/daniel2588/sarcasm/resolve/2d4453774d5a8a9801f0195f41cfa8facf69ed11/train-balanced-sarcasm.csv)

## Prepare the data

Download and extract the balanced training file, `train-balanced-sarcasm.csv`. Create the directory `data/raw/` if necessary and put the CSV there. Run [00_data_preprocessing.ipynb](../notebooks/00_data_preprocessing.ipynb) from the repository root or the notebooks directory with `seed = 522` and `subset_size = 100000`.

The notebook removes explicit sarcasm markers, blank or deleted comments, and duplicate comments (including groups with conflicting labels). It samples an equal number of comments from each class and generates these files:

```text
data/
  raw/
    train-balanced-sarcasm.csv
  processed/
    train.csv
    validation.csv
    test.csv
```

| Split | Non-sarcastic | Sarcastic | Total |
|---|---:|---:|---:|
| Train | 35,000 | 35,000 | 70,000 |
| Validation | 7,500 | 7,500 | 15,000 |
| Test | 7,500 | 7,500 | 15,000 |

Each processed CSV contains `comment`, `label` (0 = non-sarcastic, 1 = sarcastic), and `sample_id` (SHA-256 of case-folded cleaned comment text). Reuse the same files for every model. Fit text representations on training data, select hyperparameters on validation data and reserve the test set for final evaluation.

The committed [logistic regression metrics](../results/metrics/logistic_regression.json) record reference split fingerprints. Compare the regenerated sample-ID and ID-label fingerprints to these saved values before claiming that a run matches the paper. See the [LSTM guide](../docs/lstm.md) for fingerprint details.

Raw data, processed CSVs, predictions and checkpoints under `data/raw/` and `data/processed/` are ignored by Git. They are regenerated locally rather than included in the code submission.
