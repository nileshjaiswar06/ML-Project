```markdown
# MovieLens — Recommendation score matrices (mini project)

This repository builds and evaluates recommendation score matrices using the MovieLens dataset (classic 100K experiments included). It contains data preprocessing, baselines (popularity, item/user KNN, SVD), content-based utilities, evaluation code and a small demo.

Key folders

- `data/` — raw downloads and processed artifacts (processed files used by models are under `data/processed/`).
- `notebooks/` — exploratory data analysis and experiments (Jupyter notebooks).
- `src/` — reusable Python modules: data loading, preprocessing, models and evaluation.
- `scripts/` — small entry scripts to download data, run preprocessing, baselines and evaluations.
- `demo/` — Streamlit demo application (`demo/app.py`).
- `reports/` — generated figures and evaluation tables.

Quick start (Windows PowerShell)

1. Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv venv
.\\venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

2. Download the MovieLens dataset (example: 100K):

```powershell
python scripts/download_movielens.py --dataset ml-100k --out_dir data/raw
```

3. Preprocess the data (creates `data/processed/` artifacts):

```powershell
python scripts/run_preprocess.py
```

4. Run baselines or collaborative methods and produce score matrices:

```powershell
python scripts/run_baselines.py    # runs configured baseline experiments
python scripts/run_cf.py          # runs collaborative filtering experiments
python scripts/run_evaluation.py  # evaluate and produce reports/figures
```

5. Run the demo (Streamlit):

```powershell
streamlit run demo/app.py
```

Project notes

- Processed artifacts (e.g. `interaction.npz`, `movie_features.npz`, `scores_*.npz`, `topk_*.npz`) live in `data/processed/`. These are the inputs for the demo and evaluation code.
- Models implemented in `src/models/` include simple baselines, item/user KNN and a basic SVD-based recommender.
- Evaluation helpers are in `src/eval.py` and `src/visualize.py`.

Development checklist

- [x] Reproducible preprocessing pipeline (`scripts/run_preprocess.py`).
- [x] Baseline and CF experiments (`scripts/run_baselines.py`, `scripts/run_cf.py`).
- [x] Evaluation scripts that generate tables in `reports/figures/`.

Recommended next steps / Improvements

- Add a small example script that runs a minimal experiment end-to-end and prints a short summary.
- Add CI to run a tiny smoke test (e.g., run a script on a tiny sample dataset).
- Add badges (build / coverage) and a proper license file if you plan to open-source this.

Author

Student / project author

License

Add a LICENSE file if you wish to publish this project. If this is coursework, include your institution's required header or license.
```
# Movie Recommendation Score Matrix (Mini Project)

This repository contains a college mini-project that builds recommendation score matrices for the MovieLens dataset.

Structure:

- `data/` - downloaded datasets and processed artifacts (gitignored)
- `notebooks/` - Jupyter notebooks (EDA, modeling, evaluation)
- `src/` - modular python code (data loader, preprocessing, models, evaluation)
- `scripts/` - helper scripts (download dataset, run demo)
- `demo/` - Streamlit demo app
- `reports/` - project report and slides

See `requirements.txt` for Python dependencies.

Usage
1. Create a virtual environment and install dependencies:

```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Download MovieLens 100K dataset:

```
python scripts/download_movielens.py --dataset ml-100k --out_dir data/raw
```

3. Start the EDA notebook or run the demo:

```
jupyter notebook notebooks/eda_movielens.ipynb
streamlit run demo/app.py
```

Author: (student name)
