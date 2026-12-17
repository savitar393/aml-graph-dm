# AML Graph Data Mining Starter

Working title:

**Graph-Enhanced Anti-Money Laundering Detection on Enterprise-Scale Synthetic Transaction Data**

This starter repository is organized for a CRISP-DM-based Data Mining final project.

## 1. Dataset

Primary starting point:

- IBM Transactions for Anti-Money Laundering (AML)
- Start with: `HI-Small_Trans.csv`

Put the CSV file here:

```text
data/raw/HI-Small_Trans.csv
```

Expected IBM AMLworld columns:

```text
Timestamp
From Bank
Account
To Bank
Account.1
Amount Received
Receiving Currency
Amount Paid
Payment Currency
Payment Format
Is Laundering
```

The loader also attempts to normalize similar column names automatically.

## 2. Environment setup

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / WSL / macOS
# .venv\Scripts\activate       # Windows PowerShell

pip install -r requirements.txt
```

## 3. Notebook order

Run the notebooks in this order:

```text
01_data_understanding.ipynb
02_feature_engineering.ipynb
03_modeling_baseline.ipynb
04_evaluation.ipynb
```

## 4. Development order

Do not start with GNN first.

1. Load and audit the dataset.
2. Build raw transaction features.
3. Train baseline models.
4. Build graph-derived features.
5. Retrain and compare performance.
6. Add graph visualization / deployment.
7. Add GNN only as stretch work.

## 5. Main experiment

Compare these feature sets:

| Experiment | Feature set |
|---|---|
| E1 | Raw transaction features |
| E2 | Raw + temporal behavior features |
| E3 | Raw + temporal + graph-derived features |

Compare these models:

| Model | Purpose |
|---|---|
| Logistic Regression | Linear baseline |
| Random Forest | Nonlinear tree baseline |
| XGBoost | Strong gradient boosting |
| LightGBM | Large-data gradient boosting |

Main metrics:

- PR-AUC / Average Precision
- Suspicious-class F1
- Precision
- Recall
- Confusion matrix

### Temporal history benchmark

Run `python -m scripts.evaluate_temporal_history` from the repository root with scikit-learn 1.7+ and the original `data/raw/HI-Small_Trans.csv`. The runner verifies the dataset hash and chronological boundaries against the original GraphSAGE benchmark. It selects model checkpoints and F1 thresholds on validation, then writes [test metrics](results/temporal_history/test_metrics.csv). The new MLP and LightGBM are different model configurations, so this comparison is not a feature-only ablation.

Run `python -m scripts.evaluate_temporal_history --tune-mlp` to compare 12 fixed MLP configurations by validation AP. This writes `mlp_trials.csv`, `best_mlp.json`, and `test_metrics.csv` under `results/temporal_history/mlp_tuned/` without overwriting the baseline. Only the selected configuration is evaluated on test.

The history features exclude all transfers at or after the scored transaction's minute. They assume earlier transactions, including earlier transactions within validation or test, are visible when scoring. Amount comparison requires both transactions' relevant amounts and currency to be available at alert time. The test period matches the already reported baseline; use a new forward holdout for independent confirmation.

The [GraphSAGE notebook](notebooks/05_graphsage_optuna_gpu.ipynb) enables history locally and stores its scaler separately from the base preprocessor. In Kaggle, set `USE_TEMPORAL_HISTORY = True` and `HISTORY_SOURCE` to the directory containing `src/temporal_history.py`. The new GraphSAGE run has its own experiment ID; the CPU benchmark does not retrain GraphSAGE.

## 6. Deployment

### React transaction explorer

Run the frontend-only demo with Node.js 20.19+ or 22.12+:

```bash
cd dashboard
npm ci
npm run dev
```

Open the URL printed by Vite (usually `http://localhost:5173`). On Windows PowerShell, use `npm.cmd` if script execution is blocked. The explorer uses the tracked `data/sample/demo_upload.csv` and needs neither a Python environment nor a model. List filters do not remove contextual transfers from the graph. Use `npm test` (Node.js 22.12+) for the data and graph checks, or `npm run build` for a static build in `dashboard/dist/`.

### Streamlit model scoring

The starter `app/streamlit_app.py` expects a trained model in:

```text
models/best_model.joblib
```

Run:

```bash
streamlit run app/streamlit_app.py
```

The first version can be a batch scoring dashboard:
CSV upload → preprocessing → prediction score → ranked suspicious transactions.
