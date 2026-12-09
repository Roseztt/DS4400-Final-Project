"""Checks that the data, the split and the final model behave as the report says.

Run from the project folder with:  pytest
"""

import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.data import load_raw, split_train_test
from src.modeling import CATEGORICAL_FEATURES, DROPPED_FEATURES, NUMERIC_FEATURES, make_preprocessor

# SHA-256 hashes of the files as downloaded from UCI (also listed in data/README.md)
RAW_FILE_HASHES = {
    "adult.data": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
    "adult.test": "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
    "adult.names": "c248284c0b5de30c9e1958d6cdd168a34a654758b620e68f46aefa83fc0a576a",
}


# ---- Data ------------------------------------------------------------------

@pytest.mark.parametrize("file_name", RAW_FILE_HASHES)
def test_raw_file_is_unchanged(project_root, config, file_name):
    path = project_root / config["data"]["raw_dir"] / file_name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == RAW_FILE_HASHES[file_name]


def test_raw_files_load_with_expected_rows(project_root, config):
    raw = load_raw(project_root / config["data"]["raw_dir"])
    rows_per_file = raw["source_file"].value_counts()
    assert rows_per_file["adult.data"] == 32561
    assert rows_per_file["adult.test"] == 16281


def test_clean_data(clean_data):
    # 52 exact duplicates are removed from 48,842 rows
    assert len(clean_data) == 48790
    # Labels from both files end up as 0 or 1, with nothing missing
    assert set(clean_data["income"].unique()) == {0, 1}
    # No duplicates are left
    assert not clean_data.drop(columns="source_file").duplicated().any()


def test_dataset_meets_size_requirement(clean_data):
    # The brief needs at least 10,000 rows and 8 features, not counting the target
    features = clean_data.columns.drop(["income", "source_file"])
    assert len(clean_data) >= 10000
    assert len(features) >= 8


# ---- Hold-out split ----------------------------------------------------------

def test_split_sizes_and_stratification(split):
    X_train, X_test, y_train, y_test = split
    assert len(X_train) == 39032
    assert len(X_test) == 9758
    # Stratified: the >50K share is the same in both sets to 0.1 percentage points
    assert abs(y_train.mean() - y_test.mean()) < 0.001


def test_no_row_in_both_sets(split):
    X_train, X_test, _, _ = split
    assert set(X_train.index).isdisjoint(X_test.index)


def test_target_and_source_are_not_features(split):
    X_train, _, _, _ = split
    assert "income" not in X_train.columns
    assert "source_file" not in X_train.columns


def test_split_is_reproducible(clean_data, config):
    first = split_train_test(clean_data, seed=config["seed"], test_size=config["test_size"])
    second = split_train_test(clean_data, seed=config["seed"], test_size=config["test_size"])
    assert first[1].index.equals(second[1].index)


# ---- Preprocessing -----------------------------------------------------------

def test_preprocessor_drops_excluded_features():
    used = set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES)
    assert used.isdisjoint(DROPPED_FEATURES)


def test_preprocessor_learns_from_training_data_only(split):
    X_train, X_test, _, _ = split
    preprocessor = make_preprocessor().fit(X_train)
    scaler = preprocessor.named_transformers_["numeric"]

    # The scaler's means are the training means, not the means of all rows
    np.testing.assert_allclose(scaler.mean_, X_train[NUMERIC_FEATURES].mean().to_numpy())

    # Transforming the test set uses the fitted values and does not refit
    preprocessor.transform(X_test)
    np.testing.assert_allclose(scaler.mean_, X_train[NUMERIC_FEATURES].mean().to_numpy())


def test_preprocessor_handles_missing_and_unseen_categories(split):
    X_train, X_test, _, _ = split
    preprocessor = make_preprocessor().fit(X_train)

    unseen = X_test.head(3).copy()
    unseen["occupation"] = [np.nan, "Not-a-real-job", "Sales"]
    prepared = preprocessor.transform(unseen)

    assert prepared.shape == (3, 67)
    assert not np.isnan(prepared).any()


# ---- Final model ---------------------------------------------------------------

def final_model():
    # The settings that the grid search in notebook section 6.1 chose
    return Pipeline([
        ("preprocess", make_preprocessor()),
        ("model", LogisticRegression(C=1, class_weight="balanced", max_iter=1000)),
    ])


@pytest.fixture(scope="module")
def final_predictions(split, config):
    X_train, X_test, y_train, _ = split
    model = final_model().fit(X_train, y_train)
    return model.predict(X_test), model.predict_proba(X_test)[:, 1]


def test_final_model_is_reproducible(split, config, final_predictions):
    X_train, X_test, y_train, _ = split
    model = final_model().fit(X_train, y_train)
    np.testing.assert_array_equal(model.predict(X_test), final_predictions[0])
    np.testing.assert_array_equal(model.predict_proba(X_test)[:, 1], final_predictions[1])


def test_saved_test_metrics_match_the_model(project_root, config, split, final_predictions):
    # The numbers in outputs/metrics/final_test_metrics.csv (used in the report)
    # must be what the final model actually scores on the test set
    _, _, _, y_test = split
    y_pred, y_prob = final_predictions

    saved = pd.read_csv(project_root / config["outputs"]["metrics"] / "final_test_metrics.csv", index_col=0)
    saved = saved.loc["logistic regression"]

    assert saved["accuracy"] == round(accuracy_score(y_test, y_pred), 4)
    assert saved["precision"] == round(precision_score(y_test, y_pred), 4)
    assert saved["recall"] == round(recall_score(y_test, y_pred), 4)
    assert saved["F1"] == round(f1_score(y_test, y_pred), 4)
    assert saved["ROC AUC"] == round(roc_auc_score(y_test, y_prob), 4)
