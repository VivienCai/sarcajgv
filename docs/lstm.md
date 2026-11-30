# Running the SARCAJGV LSTM

**Official results are pending.** The checked-in notebook defaults to a short smoke test. Do not use smoke scores in the report.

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

## Official experiments (Google Colab)

1. Put the team's agreed `train.csv`, `validation.csv`, and `test.csv` in a Drive folder named `SARCAJGV/data/processed`. The corrected shared preprocessing at `528d0d9` has the same default sampling logic as `5400f52`, the revision cited by Logistic Regression. Prefer the exact shared files. If regenerating, confirm split membership against the team's IDs or predictions before enabling the official run. A matching file hash is sufficient; if files differ only in line endings or row order, compare ID sets per split. The LSTM audits IDs and records both file and ordered-ID hashes, but cannot deduce provenance from size and class balance.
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

4. In the configuration cell, set `SMOKE_TEST = False` and `CONFIRMED_SHARED_SPLITS = True`. Run the notebook from top to bottom. The notebook runs the baseline plus six one-factor variants, picks by sarcastic-class validation F1, and evaluates the frozen winner on the official test split. Review the output before reporting scores, and do not use test errors to choose another configuration.
5. If Colab disconnects, mount Drive again and rerun top to bottom with the same settings and runtime type. Completed trials are reused when the recorded data, settings, vocabulary, pipeline revision, and environment match. An incomplete trial restarts. A different accelerator or software stack can start a new run directory; this prevents combining hardware-dependent timings. Run only one notebook per checkpoint directory at a time.

### Outputs

| Location (relative to the project root by default) | Contents |
|---|---|
| `results/metrics/lstm.json` | Selected run, training/validation/test metrics, data fingerprints, runtime, and error-group counts |
| `results/metrics/lstm_experiments.csv` | Hyperparameters and restored-checkpoint metrics per trial |
| `results/figures/lstm_*.png` | Training lengths, learning curves, confusion matrix, and sensitivity plots |
| `data/processed/lstm_predictions/{validation,test}.csv` | `sample_id`, `label`, `prediction`, `sarcasm_probability`, in original split order |
| `data/processed/lstm_runs/<run_id>/` | Restart metadata, per-epoch histories, vocabulary, and trained weights |

Copy the small official summaries and figures back for the paper. Keep the prediction files and weights out of Git. Review the sampled false positives and false negatives in the notebook against the qualitative prompts before writing the error analysis; the notebook does not automatically label linguistic cues.
