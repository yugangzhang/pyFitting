import numpy as np
import pytest

from pyFitting import ArrayData


@pytest.fixture
def gaussian_dataset():
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 10.0, 150)
    params = {"A": 2.5, "mu": 5.0, "sigma": 1.2, "c": 0.3}
    y_true = params["A"] * np.exp(-0.5 * ((x - params["mu"]) / params["sigma"]) ** 2) + params["c"]
    y = y_true + rng.normal(0.0, 0.05, size=x.shape)
    return x, y, y_true, params


@pytest.fixture
def exponential_dataset():
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 5.0, 120)
    params = {"A": 3.0, "k": 0.8, "c": 0.2}
    y_true = params["A"] * np.exp(-params["k"] * x) + params["c"]
    y = y_true + rng.normal(0.0, 0.03, size=x.shape)
    return x, y, y_true, params


@pytest.fixture
def gaussian_data(gaussian_dataset):
    x, y, _, _ = gaussian_dataset
    return ArrayData(x, y)
