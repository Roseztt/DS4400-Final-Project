"""Preprocessing pipeline and cross-validation helpers."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL_FEATURES = ["workclass", "marital-status", "occupation", "relationship", "native-country"]

# Columns not listed above (fnlwgt, education, sex, race) are dropped by the
# ColumnTransformer. Table 2 in the notebook gives the reason for each.
DROPPED_FEATURES = ["fnlwgt", "education", "race", "sex"]

# Categories with fewer than this many training rows are grouped together
MIN_CATEGORY_ROWS = 50

# The scores used to compare models. zero_division=0 means a model that never
# predicts >50K (the majority-class rule) scores 0 instead of raising a warning.
# For every other model these give the same values as scoring="f1" etc.
SCORING = {
    "f1": make_scorer(f1_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "accuracy": make_scorer(accuracy_score),
}


def make_preprocessor():
    """Build the preprocessor. It learns nothing until it is fitted.

    Numeric columns are scaled. Categorical columns have missing values filled
    with "Missing", then are one-hot encoded, with rare categories grouped into
    one infrequent category.
    """
    categorical_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("one_hot", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=MIN_CATEGORY_ROWS,
            sparse_output=False,
        )),
    ])

    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("categorical", categorical_steps, CATEGORICAL_FEATURES),
    ])


def _setting_name(key):
    # "model__class_weight" -> "class_weight"
    return key.split("__")[-1]


def describe_grid(grid):
    """Write a grid as text, e.g. "C: 0.1, 1, 10; class_weight: None, balanced"."""
    return "; ".join(
        _setting_name(key) + ": " + ", ".join(str(value) for value in values)
        for key, values in grid.items()
    )


def describe_best(params):
    """Write the chosen settings as text, e.g. "C = 1, class_weight = balanced"."""
    return ", ".join(_setting_name(key) + " = " + str(value) for key, value in sorted(params.items()))


def cv_compare(models, X, y, cv):
    """Cross-validate each model on the same folds and return one row per model.

    models is a dict of name -> pipeline. Every pipeline is cloned for each
    fold, so the preprocessor is refitted on the training folds only.
    """
    table = pd.DataFrame()

    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
        table.loc[name, "mean F1"] = round(scores["test_f1"].mean(), 4)
        table.loc[name, "F1 std"] = round(scores["test_f1"].std(), 4)
        table.loc[name, "precision"] = round(scores["test_precision"].mean(), 4)
        table.loc[name, "recall"] = round(scores["test_recall"].mean(), 4)
        table.loc[name, "accuracy"] = round(scores["test_accuracy"].mean(), 4)

    return table
