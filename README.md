# DS4400 AE2: Predicting whether income exceeds $50K (UCI Adult)

## Project structure

```
config.json        settings (random seed, data and output paths)
requirements.txt   exact package versions
data/
  README.md        data source, citation, license and download steps
  raw/             unchanged UCI Adult files
notebooks/
  ae2_analysis.ipynb   the full analysis, run top to bottom
src/               helper Python modules
outputs/
  figures/         saved figures
  tables/          saved tables
  metrics/         saved scores
tests/             tests
```

## Setup

Requires Python 3.12. From the project folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Run the whole notebook from top to bottom:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/ae2_analysis.ipynb
```

Or open it with `jupyter notebook notebooks/ae2_analysis.ipynb` and use *Kernel → Restart & Run All*.

**Run time:** about 1 minute on an Apple M3 Pro laptop (11 CPU cores). Model tuning uses all cores (n_jobs=-1), so it may take a few minutes on a machine with fewer cores.

## Where each report figure and table is produced

| Report item | Notebook section | Output file |
|---|---|---|
| Figure 1 | 2.3 Income groups in the training set | outputs/figures/fig01_income_groups_train.png |
| Figure 2 | 2.11 Hours worked per week by income group | outputs/figures/fig02_hours_by_income_train.png |
| Figure 3 | 4.1 PCA | outputs/figures/fig03_pca_variance_train.png |
| Figure 4 | 4.2 K-means clustering | outputs/figures/fig04_kmeans_choose_k_train.png |
| Figure 5 | 7.2 Confusion matrix and ROC curve | outputs/figures/fig05_confusion_matrix_roc_test.png |
| Table 1 | 2.4 Missing values in the training set | outputs/tables/tab01_missing_values_train.csv |
| Table 2 | 2.12 Feature decisions | outputs/tables/tab02_feature_decisions.csv |
| Table 3 | 4.2 K-means clustering | outputs/tables/tab03_cluster_profiles_train.csv |
| Table 4 | Part 5: Compare classification models | outputs/tables/tab04_model_comparison_default_cv.csv |
| Table 5 | 6.4 Compare the tuned models | outputs/tables/tab05_model_comparison_tuned_cv.csv |
| Test metrics | 7.1 Test metrics | outputs/metrics/final_test_metrics.csv |
