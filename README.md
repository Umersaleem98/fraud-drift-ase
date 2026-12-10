# Fraud detection and adaptation under delayed feedback

SE-860 Advanced Software Engineering research project. The offline experiment compares logistic regression with histogram gradient boosting on chronological Sparkov transactions. A separate controlled pilot compares frozen, scheduled and drift-triggered logistic updates. The distributed serving architecture and 50 ms service objective are proposed. The reported latency covers local model inference.

## Files

- `models/` contains the two fitted model bundles, including preprocessing and the validation-selected thresholds.
- `data/controlled/` contains three generated pilot traces. Run `export_controlled.py` to regenerate them.
- `data/source.json` records the Sparkov source and SHA-256 hashes of the two original CSV files.
- `results/` contains aggregate metrics, plots, validation trials, split information and drift logs.
- `paper/` contains inputs for regenerating the experiment report.

## Run on Windows

Use PowerShell and Python 3.12. From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe test_invariants.py
.\.venv\Scripts\python.exe run.py download
.\.venv\Scripts\python.exe run.py train
.\.venv\Scripts\python.exe stream_experiment.py
.\.venv\Scripts\python.exe evaluate.py
```

Sparkov is simulated data. The original CSV files exceed GitHub's regular Git file limit and are downloaded directly from [Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection). If the automated download fails, download the files from Kaggle and place them at `data/raw/fraudTrain.csv` and `data/raw/fraudTest.csv`. Compare the files to the hashes in `data/source.json` before rerunning. The full workflow, including trace export and paper generation, is available through `RUN_ALL.ps1`.

To score a compatible raw transaction CSV using the pretrained model bundle:

```powershell
.\.venv\Scripts\python.exe predict.py path\to\transactions.csv --output predictions.csv
```

The scoring script starts with empty card histories. Include earlier observable transactions in the input when you need their history. Load only model files from a trusted source.

## Saved results

| Experiment | Setting | Average precision |
|---|---|---:|
| Sparkov test | Logistic regression | 0.5302 |
| Sparkov test | Histogram gradient boosting | 0.9176 |
| Controlled pilot | Frozen | 0.0436 |
| Controlled pilot | Scheduled | 0.1800 |
| Controlled pilot | Drift-triggered | 0.1092 |

Pilot results are means over three controlled seeds. The primary post-change window spans 30 minutes.

The esearch/ directory contains the IEEE manuscript, LaTeX source archive, 15-slide defense and its speaker guide.
