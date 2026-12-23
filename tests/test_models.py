import numpy as np
import pytest

from pyFitting import (
    ExponentialModel,
    GaussianModel,
    LinearModel,
    LorentzianModel,
    MultiPeakModel,
    PolynomialModel,
    PseudoVoigtModel,
    PowerLawModel,
)
from pyFitting.models.base import BaseModel


def test_gaussian_model_evaluate_shape():
    model = GaussianModel()
    x = np.linspace(0.0, 10.0, 50)
    y = model.evaluate(x, A=2.0, mu=5.0, sigma=1.0, c=0.1)
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))


def test_gaussian_initial_guess_keys(gaussian_dataset):
    x, y, _, _ = gaussian_dataset
    guess = GaussianModel().get_initial_guess(x, y)
    assert set(guess.keys()) == {"A", "mu", "sigma", "c"}
    assert guess["sigma"] > 0


def test_lorentzian_model_evaluate_shape():
    model = LorentzianModel()
    x = np.linspace(0.0, 10.0, 60)
    y = model.evaluate(x, A=2.0, mu=5.0, gamma=0.8, c=0.1)
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))


def test_pseudo_voigt_initial_guess_keys(gaussian_dataset):
    x, y, _, _ = gaussian_dataset
    guess = PseudoVoigtModel().get_initial_guess(x, y)
    assert set(guess.keys()) == {"A", "mu", "w", "eta", "c"}
    assert 0.0 <= guess["eta"] <= 1.0
    assert guess["w"] > 0


def test_multipeak_model_guess_has_expected_keys():
    x = np.linspace(0.0, 20.0, 400)
    y = (
        1.2
        + 4.0 * np.exp(-0.5 * ((x - 6.0) / 0.7) ** 2)
        + 2.5 * np.exp(-0.5 * ((x - 14.0) / 1.0) ** 2)
    )
    model = MultiPeakModel(n_peaks=2, shape="gaussian")
    guess = model.get_initial_guess(x, y)

    expected = {"c", "A1", "mu1", "w1", "A2", "mu2", "w2"}
    assert expected.issubset(set(guess.keys()))
    assert guess["w1"] > 0
    assert guess["w2"] > 0

    y_model = model.evaluate(x, **guess)
    assert y_model.shape == x.shape
    assert np.all(np.isfinite(y_model))


def test_exponential_initial_guess_keys(exponential_dataset):
    x, y, _, _ = exponential_dataset
    guess = ExponentialModel().get_initial_guess(x, y)
    assert set(guess.keys()) == {"A", "k", "c"}
    assert guess["A"] > 0
    assert np.isfinite(guess["k"])


def test_linear_initial_guess_matches_simple_line():
    x = np.linspace(0.0, 10.0, 30)
    y = 3.0 * x - 1.5
    guess = LinearModel().get_initial_guess(x, y)
    assert guess["a"] == pytest.approx(3.0, rel=1e-3)
    assert guess["b"] == pytest.approx(-1.5, rel=1e-3)


def test_power_law_initial_guess_recovers_parameters():
    x = np.linspace(1.0, 5.0, 60)
    y = 4.0 * x ** (-2.5)
    guess = PowerLawModel().get_initial_guess(x, y)
    assert guess["c3"] == pytest.approx(4.0, rel=1e-2)
    assert guess["n"] == pytest.approx(2.5, rel=1e-2)


def test_polynomial_model_degree_three():
    model = PolynomialModel(degree=3)
    x = np.linspace(-1.0, 1.0, 100)
    y = 1.0 - 2.0 * x + 0.5 * x**2 + 3.0 * x**3

    guess = model.get_initial_guess(x, y)
    assert set(guess.keys()) == {"c0", "c1", "c2", "c3"}
    y_model = model.evaluate(x, **guess)
    assert np.allclose(y_model, y, atol=1e-8)


def test_parameter_controls_on_base_model():
    model = GaussianModel()
    model.set_parameters(A=2.0, mu=4.0, sigma=1.1, c=0.2)
    model.set_bounds(A=(0.0, 5.0), sigma=(0.1, 3.0))
    model.fix_parameter("mu", value=4.0)

    params = model.get_parameters()
    assert params.values["A"] == 2.0
    assert params.bounds["A"] == (0.0, 5.0)
    assert params.fixed["mu"] is True

    model.free_parameter("mu")
    assert params.fixed["mu"] is False


def test_custom_base_model_minimal_implementation():
    class ParabolaModel(BaseModel):
        def evaluate(self, x, a, b, c):
            return a * x**2 + b * x + c

        def get_initial_guess(self, x, y):
            return {"a": 1.0, "b": 0.0, "c": 0.0}

    model = ParabolaModel()
    x = np.array([0.0, 1.0, 2.0])
    y = model.evaluate(x, a=2.0, b=-1.0, c=0.5)
    assert np.allclose(y, np.array([0.5, 1.5, 6.5]))
    assert model.get_initial_guess(x, y) == {"a": 1.0, "b": 0.0, "c": 0.0}
