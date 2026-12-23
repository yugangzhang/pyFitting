import numpy as np
import pytest

from pyFitting import (
    ArrayData,
    ExponentialModel,
    Fitter,
    GaussianModel,
    LocalOptimizer,
    MSELoss,
    MultiPeakModel,
)


def test_fitter_gaussian_recovers_parameters(gaussian_dataset):
    x, y, _, true_params = gaussian_dataset
    result = Fitter(ArrayData(x, y), GaussianModel()).fit()

    assert result.success
    assert result.metrics["r2"] > 0.98
    assert result.parameters.values["mu"] == pytest.approx(true_params["mu"], abs=0.2)
    assert result.parameters.values["sigma"] == pytest.approx(true_params["sigma"], abs=0.2)


def test_fitter_respects_bounds(exponential_dataset):
    x, y, _, _ = exponential_dataset
    model = ExponentialModel()
    bounds = {"A": (0.1, 10.0), "k": (0.1, 2.0), "c": (-1.0, 1.0)}
    result = Fitter(ArrayData(x, y), model).fit(bounds=bounds)

    assert result.success
    for name, (lower, upper) in bounds.items():
        value = result.parameters.values[name]
        assert lower - 1e-12 <= value <= upper + 1e-12


def test_fitter_preserves_fixed_parameter(gaussian_dataset):
    x, y, _, _ = gaussian_dataset
    model = GaussianModel()
    model.fix_parameter("mu", value=5.0)

    result = Fitter(ArrayData(x, y), model).fit()

    assert result.success
    assert result.parameters.values["mu"] == pytest.approx(5.0, abs=1e-12)
    assert "mu" not in result.parameters.get_free_names()


def test_fitter_accepts_custom_initial_guess_and_optimizer(gaussian_dataset):
    x, y, _, _ = gaussian_dataset
    model = GaussianModel()
    initial = {"A": 1.0, "mu": 4.5, "sigma": 0.8, "c": 0.1}

    result = Fitter(
        ArrayData(x, y),
        model,
        optimizer=LocalOptimizer("SLSQP"),
    ).fit(initial_guess=initial, maxiter=500)

    assert result.success
    assert result.nfev > 0
    assert result.metrics["r2"] > 0.95


def test_fitter_with_log_loss(exponential_dataset):
    x, y, _, _ = exponential_dataset
    data = ArrayData(x, np.maximum(y, 1e-6))
    model = ExponentialModel()
    loss = MSELoss(use_log=True)

    result = Fitter(data, model, loss=loss).fit()

    assert result.success
    assert np.isfinite(result.metrics["r2_log"])


def test_fit_result_helpers(gaussian_data):
    result = Fitter(gaussian_data, GaussianModel()).fit()

    as_dict = result.to_dict()
    as_df = result.to_dataframe()
    residuals = result.get_residuals()
    rel_residuals = result.get_relative_residuals_percent()

    assert "parameters" in as_dict
    assert "metrics" in as_dict
    assert as_df.shape[0] == 1
    assert len(residuals) == len(gaussian_data)
    assert len(rel_residuals) == len(gaussian_data)


def test_fitter_multipeak_gaussian_recovers_centers():
    rng = np.random.default_rng(1234)
    x = np.linspace(0.0, 20.0, 500)
    y_clean = (
        0.8
        + 3.5 * np.exp(-0.5 * ((x - 5.5) / 0.6) ** 2)
        + 2.2 * np.exp(-0.5 * ((x - 13.0) / 1.1) ** 2)
    )
    y = y_clean + 0.03 * rng.standard_normal(len(x))

    model = MultiPeakModel(n_peaks=2, shape="gaussian")
    bounds = {
        "c": (-2.0, 5.0),
        "A1": (0.0, 10.0), "mu1": (0.0, 20.0), "w1": (0.05, 5.0),
        "A2": (0.0, 10.0), "mu2": (0.0, 20.0), "w2": (0.05, 5.0),
    }

    result = Fitter(ArrayData(x, y), model).fit(bounds=bounds, maxiter=1500)

    assert result.success
    assert result.metrics["r2"] > 0.97
    assert result.parameters.values["mu1"] == pytest.approx(5.5, abs=0.5)
    assert result.parameters.values["mu2"] == pytest.approx(13.0, abs=0.5)
