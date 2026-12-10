"""Load, clean and split the UCI Adult data.

The notebook calls these functions one step at a time so it can print what
each step changes. The tests call load_clean_data() and split_train_test()
so they check exactly the same steps.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Column names, copied from adult.names (the data files have no header row)
COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

TARGET = "income"
SOURCE_COLUMN = "source_file"

# >50K is the positive class (1), <=50K the negative class (0)
INCOME_TO_NUMBER = {"<=50K": 0, ">50K": 1}


def load_config(project_root):
    """Read config.json from the project folder."""
    with open(Path(project_root) / "config.json") as file:
        return json.load(file)


def read_raw_file(path, skip_first_line=False):
    """Read one raw Adult file.

    Spaces after commas are ignored and "?" is read as a missing value.
    The first line of adult.test is a note, not data, so it can be skipped.
    """
    rows_to_skip = 0
    if skip_first_line:
        rows_to_skip = 1

    return pd.read_csv(
        path,
        header=None,
        names=COLUMNS,
        skipinitialspace=True,
        na_values="?",
        skiprows=rows_to_skip,
    )


def load_raw(raw_dir):
    """Read adult.data and adult.test and stack them into one table.

    A source_file column records which file each row came from. It is only
    for bookkeeping and is never used as a feature.
    """
    raw_dir = Path(raw_dir)
    adult_data = read_raw_file(raw_dir / "adult.data")
    adult_test = read_raw_file(raw_dir / "adult.test", skip_first_line=True)

    adult_data[SOURCE_COLUMN] = "adult.data"
    adult_test[SOURCE_COLUMN] = "adult.test"

    return pd.concat([adult_data, adult_test], ignore_index=True)


def strip_income_labels(df):
    """Remove the full stop that adult.test adds to its labels (">50K." -> ">50K")."""
    df = df.copy()
    df[TARGET] = df[TARGET].str.rstrip(".")
    return df


def encode_income(df):
    """Code >50K as 1 and <=50K as 0."""
    df = df.copy()
    df[TARGET] = df[TARGET].map(INCOME_TO_NUMBER)
    return df


def drop_duplicate_records(df):
    """Keep the first of any rows that match on all 14 features and income.

    source_file is left out of the comparison because it only records which
    file a row came from.
    """
    columns_to_compare = df.columns.drop(SOURCE_COLUMN)
    df = df.drop_duplicates(subset=columns_to_compare, keep="first")
    return df.reset_index(drop=True)


def load_clean_data(raw_dir):
    """Run every rule-based cleaning step in the same order as the notebook."""
    df = load_raw(raw_dir)
    df = strip_income_labels(df)
    df = encode_income(df)
    return drop_duplicate_records(df)


def split_train_test(df, seed, test_size):
    """Make the single stratified hold-out split.

    Returns X_train, X_test, y_train, y_test. The target and source_file
    columns are removed from the inputs.
    """
    X = df.drop(columns=[TARGET, SOURCE_COLUMN])
    y = df[TARGET]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
