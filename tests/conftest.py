"""Fixtures shared by the tests."""
from pathlib import Path

import pytest

import romanspec


@pytest.fixture
def checkout() -> Path:
    """The checkout around the package. A test that reads its files (configurations, ``slurm/``) is skipped for an installed package."""
    top = Path(romanspec.__file__).parents[2]
    if not (top / "config_ozstar.yaml").exists():
        pytest.skip("needs the files of a checkout: config_ozstar.yaml, config_basic.yaml, slurm/")
    return top
