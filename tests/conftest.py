"""Shared fixtures: one small generated dataset and one trained bundle per test session."""

from __future__ import annotations

from pathlib import Path

import pytest

from offcourse.dataset import Dataset, generate_dataset, load_dataset
from offcourse.models import TrainingResult, train_and_evaluate


@pytest.fixture(scope="session")
def tiny_dataset_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("tiny_dataset")
    generate_dataset(
        path,
        seed=42,
        normal_per_kind=2,
        anomaly_per_class=2,
    )
    return path


@pytest.fixture(scope="session")
def tiny_dataset(tiny_dataset_path: Path) -> Dataset:
    return load_dataset(tiny_dataset_path)


@pytest.fixture(scope="session")
def tiny_windows(tiny_dataset: Dataset):
    return tiny_dataset.window_dataset()


@pytest.fixture(scope="session")
def trained(tiny_windows) -> TrainingResult:
    return train_and_evaluate(tiny_windows, seed=7)
