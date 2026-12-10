"""Checks that the data, the split and the final model match what the notebook reports.

Run from the project folder with:  pytest
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_config, load_raw, load_clean_data, split_train_test
from src.modeling import make_preprocessor, NUMERIC_FEATURES

config = load_config(PROJECT_ROOT)
raw_dir = PROJECT_ROOT / config["data"]["raw_dir"]

clean_data = load_clean_data(raw_dir)
X_train, X_test, y_train, y_test = split_train_test(clean_data, seed=config["seed"], test_size=config["test_size"])


def test_raw_files_have_expected_rows():
    raw = load_raw(raw_dir)
    rows_per_file = raw["source_file"].value_counts()

    assert rows_per_file["adult.data"] == 32561
    assert rows_per_file["adult.test"] == 16281


def test_clean_data():
    assert len(clean_data) == 48790

    labels = sorted(clean_data["income"].unique())
    assert labels == [0, 1]

    duplicates = clean_data.drop(columns="source_file").duplicated()
    assert duplicates.sum() == 0


def test_split_sizes():
    assert len(X_train) == 39032
    assert len(X_test) == 9758

    difference = abs(y_train.mean() - y_test.mean())
    assert difference < 0.001


def test_no_row_in_both_sets():
    shared_rows = X_train.index.intersection(X_test.index)
    assert len(shared_rows) == 0


def test_target_is_not_a_feature():
    assert "income" not in X_train.columns
    assert "source_file" not in X_train.columns


def test_preprocessor_learns_from_training_data_only():
    preprocessor = make_preprocessor()
    preprocessor.fit(X_train)

    scaler = preprocessor.named_transformers_["numeric"]
    training_means = X_train[NUMERIC_FEATURES].mean().to_numpy()

    assert np.allclose(scaler.mean_, training_means)


def test_preprocessor_handles_unseen_categories():
    preprocessor = make_preprocessor()
    preprocessor.fit(X_train)

    new_rows = X_test.head(3).copy()
    new_rows["occupation"] = [np.nan, "Not-a-real-job", "Sales"]
    prepared = preprocessor.transform(new_rows)

    assert prepared.shape == (3, 67)
    assert not np.isnan(prepared).any()


def test_saved_metrics_match_final_model():
    final_model = Pipeline([
        ("preprocess", make_preprocessor()),
        ("model", LogisticRegression(C=1, class_weight="balanced", max_iter=1000)),
    ])
    final_model.fit(X_train, y_train)

    y_pred = final_model.predict(X_test)
    y_prob = final_model.predict_proba(X_test)[:, 1]

    metrics_file = PROJECT_ROOT / config["outputs"]["metrics"] / "final_test_metrics.csv"
    saved = pd.read_csv(metrics_file, index_col=0)
    saved = saved.loc["logistic regression"]

    assert saved["accuracy"] == round(accuracy_score(y_test, y_pred), 4)
    assert saved["precision"] == round(precision_score(y_test, y_pred), 4)
    assert saved["recall"] == round(recall_score(y_test, y_pred), 4)
    assert saved["F1"] == round(f1_score(y_test, y_pred), 4)
    assert saved["ROC AUC"] == round(roc_auc_score(y_test, y_prob), 4)
