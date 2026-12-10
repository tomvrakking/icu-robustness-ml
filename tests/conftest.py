"""Fixtures shared by the test files (invented data only)."""
import pytest

from src.corruption import corruptions as C
from tests.helpers import synthetic_hourly, write_dataset


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("d") / "data")


@pytest.fixture
def hourly():
    return synthetic_hourly()


@pytest.fixture
def scales(hourly):
    return C.fit_scales(hourly)
