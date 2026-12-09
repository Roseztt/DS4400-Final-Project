"""Shared fixtures. Makes src/ importable when pytest runs from the project folder."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_clean_data, load_config, split_train_test  # noqa: E402


@pytest.fixture(scope="session")
def project_root():
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def config():
    return load_config(PROJECT_ROOT)


@pytest.fixture(scope="session")
def clean_data(config):
    return load_clean_data(PROJECT_ROOT / config["data"]["raw_dir"])


@pytest.fixture(scope="session")
def split(clean_data, config):
    return split_train_test(clean_data, seed=config["seed"], test_size=config["test_size"])
