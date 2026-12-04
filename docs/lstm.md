# Running the SARCAJGV LSTM

## Official results

Run `45cae0ba8d3ec00d` completed on an Apple M5 CPU (Python 3.12.16, TensorFlow 2.21.0, Keras 3.15.1, seed 522). All three SARC split fingerprints match the Logistic Regression run. The test comparison below uses the same 15,000 comments, label 1 as the positive class, and a 0.5 decision threshold.

| Held-out test metric | LSTM | Logistic Regression |
|---|---:|---:|
| Accuracy | 69.02% | 67.21% |
| Sarcasm precision | 71.92% | 68.45% |
| Sarcasm recall | 62.40% | 63.84% |
| Sarcasm F1 | 0.6682 | 0.6606 |

The LSTM made 380 fewer false positives and 108 more false negatives. Its F1 was 0.0076 higher on this split. This is a single-seed comparison; statistical significance was not tested.

Of the seven configurations, the 32-unit LSTM with dropout 0.3 and Adam learning rate 0.001 had the highest validation F1 (0.6659). Its training and validation accuracies were 75.92% and 69.05% at the restored checkpoint. Training loss fell while validation loss rose after epoch 1, consistent with overfitting; early stopping restored epoch 1 after four epochs. The model had 2,580,641 trainable parameters. The selected fit took 31.07 s, or 34.75 s including shared text preparation; all seven fits totaled 380.03 s.

Start with the [confusion matrix](../results/figures/lstm_test_confusion_matrix.png), [loss curves](../results/figures/lstm_learning_loss.png), and [validation F1 sweep](../results/figures/lstm_hyperparameters_validation_f1.png). The [metrics JSON](../results/metrics/lstm.json) includes the data fingerprints and error groups; the [trial CSV](../results/metrics/lstm_experiments.csv) includes every configuration. The notebook defaults to smoke mode; those outputs are separate and should not be used in the report.

## Local verification (Mac / VS Code)

Open the repository in VS Code and select **Python 3.12 (SARCAJGV LSTM)** in `notebooks/04_lstm.ipynb`. If VS Code remembers a different interpreter, choose **Select Another Kernel** and select that Jupyter kernel or the Python environment at `.venv/bin/python`. The setup cell prints the interpreter it actually used. For an existing environment, run from the repository root:

```bash
source .venv/bin/activate
jupyter lab notebooks/04_lstm.ipynb
```

To rebuild the local environment or register the kernel on a new machine:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name sarcajgv-lstm --display-name 'Python 3.12 (SARCAJGV LSTM)'
```

Run all cells with `SMOKE_TEST = True`. The notebook uses balanced slices of local `train.csv` and `validation.csv` if both are present, or generates a labeled synthetic CSV fixture if neither is present. It does not open the team's test CSV during a smoke run. All smoke outputs go under ignored `results/lstm_smoke/`.

To reproduce the official run locally, use the verified splits below, set `SMOKE_TEST = False` and `ALLOW_FULL_CPU = True`, and run all cells using the same kernel. Colab is optional. To keep the published local results intact during another run, set `SARCAJGV_REPORT_ROOT` to a separate directory before the setup cell.

## Prepare and verify the shared splits

Use the exact team CSVs if available. To regenerate them, put the balanced SARC source at `data/raw/train-balanced-sarcasm.csv` and run [`notebooks/00_data_preprocessing.ipynb`](../notebooks/00_data_preprocessing.ipynb) from the repository root or `notebooks/` folder. Keep `subset_size = 100000` and seed `522`. The integer sampling fix is `071aec4`, included in merge `528d0d9`, the preprocessing revision used by the merged Logistic Regression run. If the notebook's Kaggle download is unavailable, the [pinned SARC mirror used to regenerate the matching splits](https://huggingface.co/datasets/daniel2588/sarcasm/resolve/2d4453774d5a8a9801f0195f41cfa8facf69ed11/train-balanced-sarcasm.csv) is an alternative.

[`notebooks/01_logistic_regression.ipynb`](../notebooks/01_logistic_regression.ipynb), merged in PR #2 (`0d1d0cf`), publishes reference hashes in [`results/metrics/logistic_regression.json`](../results/metrics/logistic_regression.json). Both notebooks use `sample_ids_sha256` for sorted IDs and `sample_id_labels_sha256` for sorted `(sample_id, label)` pairs, serialized as `sample_id<TAB>label` with labels `0` or `1`. Both hash UTF-8 lines joined by newlines without a trailing newline. Official runs require both fingerprints to match on all three splits; smoke mode compares the full train and validation inputs before sampling. The original raw-file and ordered-ID hashes still key checkpoint recovery.

The label hashes in the reference JSON were backfilled from the regenerated benchmark files. All three files match the original LSTM run's recorded byte hashes, and the saved LSTM validation and test predictions agree on the label for every ID. The files also match the original Logistic Regression ID-only hashes. Jennifer subsequently [confirmed all three ID–label fingerprints against her original Logistic Regression CSVs](https://github.com/VivienCai/sarcajgv/pull/5#pullrequestreview-6175399825). The published scores are unchanged.

## Official experiments (Google Colab)

1. Upload the verified `train.csv`, `validation.csv`, and `test.csv` to `MyDrive/SARCAJGV/data/processed/`. Copy the merged `results/metrics/logistic_regression.json` to `MyDrive/SARCAJGV/results/metrics/logistic_regression.json` as the reference. Keep the input files in place so a reconnect can reuse completed trials.
2. Upload the current `notebooks/04_lstm.ipynb` to Colab and choose **Runtime → Change runtime type → GPU**. Use Colab's preinstalled TensorFlow/Keras and CUDA stack rather than blindly applying the Mac package pins. The notebook logs the versions and detected GPU. Colab/GPU execution has not yet been verified.
3. Add a cell above the notebook's setup cell and run it after connecting:

   ```python
   import os
   from google.colab import drive

   drive.mount('/content/drive')
   os.environ['SARCAJGV_ROOT'] = '/content/drive/MyDrive/SARCAJGV'
   # Defaults under ROOT: data/processed, data/processed/lstm_runs, and results.
   # Override SARCAJGV_DATA_DIR, SARCAJGV_RUN_DIR, or SARCAJGV_REPORT_ROOT if needed.
   ```

4. In the configuration cell, set `SMOKE_TEST = False` and leave `ALLOW_FULL_CPU = False`. Run the setup and data-loading cells first. Confirm a GPU is detected and the data cell prints `Dataset verification: all_three_match`. Then run the remaining cells. The notebook runs the baseline plus six one-factor variants, picks by sarcastic-class validation F1, and evaluates the frozen winner on the official test split. Review the output before reporting scores, and do not use test errors to choose another configuration.
5. If Colab disconnects, mount Drive again and rerun top to bottom with the same settings and runtime type. Completed trials are reused when the recorded data, settings, vocabulary, pipeline revision, and environment match. An incomplete trial restarts. A different accelerator or software stack can start a new run directory; this prevents combining hardware-dependent timings. Run only one notebook per checkpoint directory at a time.

During the sweep, the checkpoint directory's `lstm_experiments.csv` is updated. Figures are staged under the checkpoint root (the initial EDA figure is moved into the run directory once its ID is known). The published figures, metrics CSV and JSON are written only at final export, after held-out evaluation succeeds. Individual files are replaced atomically; publication of the entire collection is not a single filesystem transaction.

### Outputs

| Location (relative to the project root by default) | Contents |
|---|---|
| `results/metrics/lstm.json` | Selected run, training/validation/test metrics, data fingerprints, runtime, and error-group counts |
| `results/metrics/lstm_experiments.csv` | Hyperparameters and restored-checkpoint metrics per trial |
| `results/figures/lstm_*.png` | Training lengths, learning curves, confusion matrix, and sensitivity plots |
| `data/processed/lstm_predictions/{validation,test}.csv` | `sample_id`, `label`, `prediction`, `sarcasm_probability`, in original split order |
| `data/processed/lstm_runs/<run_id>/` | Restart metadata, per-epoch histories, vocabulary, and trained weights |

Copy the small official summaries and figures back for the paper. Check that `lstm.json` says `official_run_completed` and `all_three_match`. Both models use label 1 and a `>= 0.5` threshold; join their predictions by `sample_id` when comparing individual errors. Keep the prediction files and weights out of Git. Review the sampled false positives and false negatives in the notebook against the qualitative prompts before writing the error analysis. Logistic Regression fit timing includes TF-IDF fitting and classifier fitting on CPU; LSTM fit timing includes per-epoch validation and runs on a different device, so report the timing scope and hardware with the comparison.
