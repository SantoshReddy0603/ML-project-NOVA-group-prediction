# How Processed Is This Food? — NOVA Group Prediction

Multi-class classification of packaged food products into **NOVA processing groups 1–4** (1: unprocessed/minimally processed, 2: processed culinary ingredients, 3: processed foods, 4: ultra-processed foods) using Open Food Facts (OFF). Across 10 benchmarked models evaluated on a frozen, recipe-group-isolated test split of **60,003** products, **LightGBM** achieves **0.9979 test macro-F1** (95% CI: 0.9973–0.9984; accuracy: 0.9986). Because Open Food Facts assigns NOVA labels via a deterministic marker rule over ingredient, additive, and category taxonomies—our independent replica [`src/nova/rules/off_nova.py`](src/nova/rules/off_nova.py) reproduces **99.66%** of **1,090,092** cleaned labels—the project pairs full-pipeline benchmarking with systematic analyses of information-group ablation (**Task A**), efficiency Pareto frontiers (**Task C**), error provenance and live OFF label-noise verification (**Task E**), and TreeSHAP/rule-alignment interpretability (**Task F**), integrated into a multi-page Streamlit UI.

---

## Team

Team W, PID 1

- Gagan Syam Reddy
- Santosh Reddy
- Rishi Kowsik
- Vutukuru Rohith
- Malikireddy Sai Ranga Reddy

---

## Dataset & Provenance

- **Source:** Open Food Facts product database (`openfoodfacts/product-database`, `food.parquet` on Hugging Face)
- **Download Date:** `2026-11-19T14:52:18Z` (`1,116,015` extracted rows with valid NOVA 1–4; `1,090,092` rows / `917,143` recipe clusters after cleaning; `300,000` stratified working sample split `239,997` train / `60,003` test)
- **Licence:** Open Database License (**ODbL 1.0**); contents under Database Contents License (**DbCL 1.0**)
- **Leakage Controls:** `nova_group`, `nova_groups`, `nova_groups_tags`, and tags prefixed `en:nova` / `en:ultra-processed` are excluded in [`src/nova/config.py`](src/nova/config.py). Rule-replica outputs and markers are strictly analysis-only and never enter model features.

---

## Environment Setup

- **Python:** 3.12 (`python3.12 -m venv ~/venvs/nova && ~/venvs/nova/bin/pip install -r requirements.txt`)
- **Data Directory:** Defaults to `~/nova_data`, or override via `export NOVA_DATA=/path/to/nova_data`
- **Hardware & Thread Cap:** Designed to run within ~7.6 GB RAM (heavy steps execute sequentially with DuckDB memory capped at 2.0–2.5 GB). On hybrid P/E-core CPUs, cap thread pools to 8:
  ```bash
  export PYTHONPATH=src PYTHONUNBUFFERED=1
  export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
  ```

---

## Pipeline Run Order

Run all commands from the repository root (`PYTHONPATH=src`):

```bash
PY=~/venvs/nova/bin/python

# 1. Data extraction, cleaning & group-isolated split
$PY -m nova.data.extract              # DuckDB over food.parquet -> off_nova_raw.parquet + extract_meta.json
$PY -m nova.data.clean                # Physical validity, missingness, dedup clusters -> off_nova_clean.parquet
$PY -m nova.data.split                # 300k working set, frozen 80/20 group split, 5 inner folds

# 2. Rule replica & Exploratory Data Analysis (excludes test split)
$PY -m nova.rules.agreement           # OFF rule replica over cleaned products -> replica.parquet
$PY -m nova.analysis.eda              # EDA tables & figures -> results/figures/eda/, results/tables/eda_*

# 3. Shared feature engineering & cached sparse matrices (2,569 features across N, A, I, C, M)
$PY -m nova.features.cache            # Fits FeatureBuilder on train -> models/feature_builder.joblib

# 4. Benchmark: DT study, PCA study, Optuna tuning, 240k refits, OOF offsets & results table
bash scripts/run_benchmark.sh         # Resumable runner; writes results/results_table.{csv,md}

# 5. Additional graded analyses & efficiency frontier
$PY -m nova.analysis.ablation subsets # Task A: 31 subsets x 3 seeds + exact Shapley attribution
$PY -m nova.analysis.ablation ladder  # Task A: 8 models x 13 feature configurations
$PY -m nova.analysis.ablation plots   # Task A: Shapley, heatmap, cumulative & LOO figures
$PY -m nova.analysis.efficiency       # Task C: Efficiency Pareto frontier (time, latency, size)
$PY -m nova.analysis.errors           # Task E: Confusion grid, provenance, OOF flags & live OFF audit
$PY -m nova.analysis.explain          # Task F: Multi-booster TreeSHAP, permutation, DT vs rule, counterfactuals
$PY -m nova.analysis.vocab_study      # Does a larger tag vocabulary fix rare-marker errors? (inner fold 0 only)

# 6. Interactive Streamlit UI (loads saved models/*.joblib and results/)
PYTHONPATH=src streamlit run app/streamlit_app.py
```

---

## Project Layout & Outputs

```text
├── app/                         # Streamlit UI: Predict, Benchmark, Insights, What-If, Batch Predict
├── notebooks/01_eda.ipynb       # Exploratory analysis notebook
├── scripts/run_benchmark.sh     # End-to-end resumable benchmark runner
├── src/nova/
│   ├── config.py                # Paths, constants, nutrient list, leakage guards
│   ├── data/                    # extract.py, clean.py, split.py
│   ├── features/                # build.py (shared FeatureBuilder), cache.py
│   ├── rules/                   # off_nova.py, agreement.py, off_markers.json
│   ├── models/                  # zoo.py, tune.py, tree_study.py, pca_study.py, train.py, decision.py, evaluate.py
│   └── analysis/                # style.py, eda.py, ablation.py, ablation_plots.py, efficiency.py, errors.py, explain.py, vocab_study.py
├── results/
│   ├── results_table.{csv,md}   # Complete test benchmark across all 10 models
│   ├── metrics/<model>.json     # Per-model test metrics, confusion matrices, OOF-tuned thresholds
│   ├── tuning/<model>.json      # Optuna / CV tuning histories and curves
│   ├── tables/                  # EDA, cleaning, split, ablation, efficiency, error & SHAP summaries
│   └── figures/                 # eda/, models/, ablation/, efficiency/, errors/, explain/
└── models/                      # Gitignored fitted *.joblib artefacts + feature_builder.joblib
```

---

## Key Findings

| Model | Test Macro-F1 | 95% CI | Accuracy | Train (s) | Infer (ms/1k) | Size (MB) |
|---|---:|---|---:|---:|---:|---:|
| **LightGBM** | **0.9979** | 0.9973–0.9984 | 0.9986 | 168.3 | 48.5 | 1.25 |
| XGBoost | 0.9968 | 0.9961–0.9974 | 0.9979 | 173.7 | 27.7 | 1.32 |
| Gradient Boosting (sklearn) | 0.9964 | 0.9957–0.9970 | 0.9977 | 3180.2 | 107.7 | 2.39 |
| CatBoost | 0.9960 | 0.9953–0.9967 | 0.9976 | 573.5 | 22.0 | 1.05 |
| Random Forest | 0.9951 | 0.9943–0.9957 | 0.9967 | 1287.4 | 29.4 | 40.23 |
| Decision Tree (1-SE pruned) | 0.9912 | 0.9902–0.9922 | 0.9942 | 84.3 | 2.6 | 0.01 |
| Logistic regression (dense) | 0.9862 | 0.9850–0.9875 | 0.9903 | 59.9 | 11.5 | 0.02 |
| PCA + Logistic regression | 0.9857 | 0.9844–0.9868 | 0.9898 | 50.0 | 9.6 | 0.87 |
| AdaBoost (SAMME) | 0.9782 | 0.9769–0.9796 | 0.9818 | 3730.6 | 64.1 | 0.42 |
| Majority class | 0.1956 | 0.1949–0.1963 | 0.6427 | 0.1 | 0.0 | 0.00 |
