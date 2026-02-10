import numpy as np
import pytest

from pyFitting import LocalOptimizer, compare_optimizers


def quadratic_objective(x):
    return (x[0] - 1.0) ** 2 + (x[1] + 2.0) ** 2


@pytest.mark.parametrize("method", ["SLSQP", "L-BFGS-B", "Powell", "trust-constr"])
def test_local_optimizer_converges_on_quadratic(method):
    optimizer = LocalOptimizer(method=method)
    x0 = np.array([5.0, -4.0])
    bounds = [(-10.0, 10.0), (-10.0, 10.0)]

    result = optimizer.optimize(quadratic_objective, x0, bounds)

    assert result.success
    assert result.fun < 1e-6
    assert result.x[0] == pytest.approx(1.0, abs=1e-3)
    assert result.x[1] == pytest.approx(-2.0, abs=1e-3)


def test_local_optimizer_tnc_reaches_low_objective():
    optimizer = LocalOptimizer(method="TNC")
    x0 = np.array([5.0, -4.0])
    bounds = [(-10.0, 10.0), (-10.0, 10.0)]

    result = optimizer.optimize(quadratic_objective, x0, bounds)

    assert result.fun < 1e-4
    assert np.all(np.isfinite(result.x))


def test_compare_optimizers_returns_requested_methods():
    x0 = np.array([4.0, -3.0])
    bounds = [(-10.0, 10.0), (-10.0, 10.0)]
    methods = ["SLSQP", "Powell"]

    results = compare_optimizers(quadratic_objective, x0, bounds, methods=methods)

    assert set(results.keys()) == set(methods)
    for method in methods:
        assert results[method].fun < 1e-4
        assert np.all(np.isfinite(results[method].x))
