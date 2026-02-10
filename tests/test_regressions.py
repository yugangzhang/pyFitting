import warnings

import numpy as np
import pytest
from scipy.optimize import OptimizeWarning

from pyFitting import ArrayData, Fitter, GaussianModel, LocalOptimizer


def _make_gaussian_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 10.0, 120)
    y = 2.5 * np.exp(-0.5 * ((x - 5.0) / 1.2) ** 2) + 0.3
    y += rng.normal(0.0, 0.05, size=x.shape)
    return x, y


def test_fixed_parameter_value_is_preserved():
    x, y = _make_gaussian_data()
    model = GaussianModel()
    model.fix_parameter("mu", value=5.0)

    result = Fitter(ArrayData(x, y), model).fit()

    assert result.parameters.values["mu"] == pytest.approx(5.0, abs=1e-12)
    assert "mu" not in result.parameters.get_free_names()


def test_array_data_default_mask_keeps_finite_nonpositive_values():
    data = ArrayData(x=[0.0, 1.0, 2.0], y=[1.0, 0.0, -1.0])

    assert len(data) == 3
    assert np.allclose(data.get_y(), [1.0, 0.0, -1.0])


def test_local_optimizer_defaults_do_not_emit_unknown_option_warning():
    x, y = _make_gaussian_data(seed=1)
    model = GaussianModel()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = Fitter(
            ArrayData(x, y),
            model,
            optimizer=LocalOptimizer("trust-constr"),
        ).fit()

    assert result.success
    assert not any(
        issubclass(w.category, OptimizeWarning)
        and "Unknown solver options" in str(w.message)
        for w in caught
    )
