# DS4400 AE2: Predicting whether income exceeds $50K (UCI Adult)

## Project structure

```
config.json        settings: random seed, test-set size, CV folds, data and output paths
requirements.txt   every package pinned to an exact version (pip freeze)
data/
  README.md        data source, citation, license and download steps
  raw/             unchanged UCI Adult files
notebooks/
  ae2_analysis.ipynb   the full analysis, run top to bottom
src/
  data.py          load the raw files, clean the labels, remove duplicates, make the split
  modeling.py      the preprocessing pipeline and the cross-validation comparison
outputs/
  figures/         saved figures
  tables/          saved tables
  metrics/         saved test-set scores
tests/
  test_pipeline.py checks on the data, the split, the pipeline and the final model
```

The notebook reads its settings from `config.json` and imports its helpers from `src/`, so the tests check the same code the notebook runs.

## Setup

Requires Python 3.12. From the project folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Run the whole notebook from top to bottom (this rewrites everything in `outputs/`):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/ae2_analysis.ipynb
```

Or open it with `jupyter notebook notebooks/ae2_analysis.ipynb` and use *Kernel → Restart & Run All*.

**Run time:** about 3 minutes on an Apple M3 Pro laptop (11 CPU cores). Model tuning uses all cores (`n_jobs=-1`), so it takes longer on a machine with fewer cores. The SVM grid search is the slowest step.

Every random step uses the seed in `config.json` (42), and cross-validation uses fixed (unshuffled) stratified folds, so running the notebook twice gives identical outputs.

## Tests

From the project folder, with the environment activated:

```bash
pytest
```

The tests take a few seconds. They check that:

- the raw files match the SHA-256 hashes in `data/README.md` and load with the expected row counts
- cleaning leaves 48,790 rows with 0/1 labels and no duplicates
- the split gives 39,032 training and 9,758 test rows, is stratified, has no row in both sets and is the same every time
- the preprocessor learns only from the data it is fitted on and handles missing and unseen categories
- the final model gives identical predictions when refitted, and its test scores equal those saved in `outputs/metrics/final_test_metrics.csv`

## Where each report figure and table is produced

| Report item | Notebook section | Output file |
|---|---|---|
| Figure 1 | 2.3 Income groups in the training set | outputs/figures/fig01_income_groups_train.png |
| Figure 2 | 2.11 Hours worked per week by income group | outputs/figures/fig02_hours_by_income_train.png |
| Figure 3 | 2.12 Correlation between the numeric features | outputs/figures/fig03_correlation_numeric_train.png |
| Figure 4 | 4.1 PCA | outputs/figures/fig04_pca_variance_train.png |
| Figure 5 | 4.2 K-means clustering | outputs/figures/fig05_kmeans_choose_k_train.png |
| Figure 6 | 4.2 K-means clustering | outputs/figures/fig06_kmeans_k2_vs_k4_train.png |
| Figure 7 | 6.4 Compare the tuned models | outputs/figures/fig07_tuned_models_cv_train.png |
| Figure 8 | 7.2 Confusion matrix and ROC curve | outputs/figures/fig08_confusion_matrix_roc_test.png |
| Figure 9 | 7.3 Recall for part-time workers and women | outputs/figures/fig09_recall_by_group_test.png |
| Table 1 | 2.4 Missing values in the training set | outputs/tables/tab01_missing_values_train.csv |
| Table 2 | 2.13 Feature decisions | outputs/tables/tab02_feature_decisions.csv |
| Table 3 | 4.2 K-means clustering | outputs/tables/tab03_cluster_profiles_train.csv |
| Table 4 | 6.4 Compare the tuned models | outputs/tables/tab04_model_comparison_tuned_cv.csv |
| Test metrics | 7.1 Test metrics | outputs/metrics/final_test_metrics.csv |
| Confusion matrix counts | 7.2 Confusion matrix and ROC curve | outputs/metrics/confusion_matrix_test.csv |
| Recall for part-time workers, women and men | 7.3 Recall for part-time workers and women | outputs/metrics/recall_by_group_test.csv |
