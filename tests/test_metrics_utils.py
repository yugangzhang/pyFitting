import numpy as np
import pytest

from pyFitting import Fitter, GaussianModel
from pyFitting.evaluation.metrics import evaluate
from pyFitting.utils.common import get_ab_correlation, get_similarity_by_overlap


def test_evaluate_metrics_returns_expected_keys(gaussian_data):
    result = Fitter(gaussian_data, GaussianModel()).fit()
    metrics = evaluate(
        y_data=result.data.get_y(),
        y_fit=result.y_fit,
        weights=result.data.get_weights(),
        n_params=len(result.parameters.get_free_params()),
    )

    expected = {
        "r2",
        "r2_log",
        "overlap",
        "correlation",
        "pearson_r",
        "chi2",
        "chi2_reduced",
        "rmse",
        "mae",
    }
    assert expected.issubset(metrics.keys())
    assert np.isfinite(metrics["r2"])
    assert np.isfinite(metrics["rmse"])


def test_get_ab_correlation_matches_known_cases():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([2.0, 4.0, 6.0, 8.0])
    c = np.array([-2.0, -4.0, -6.0, -8.0])

    assert get_ab_correlation(a, b) == pytest.approx(1.0, abs=1e-12)
    assert get_ab_correlation(a, c) == pytest.approx(-1.0, abs=1e-12)


def test_get_ab_correlation_rejects_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        get_ab_correlation(np.array([1.0, 2.0]), np.array([1.0]))


def test_similarity_by_overlap_known_cases():
    y1 = np.array([1.0, 2.0, 3.0])
    y2 = np.array([1.0, 2.0, 3.0])
    y3 = np.array([0.0, 0.0, 1.0])

    assert get_similarity_by_overlap(y1, y2) == pytest.approx(1.0, abs=1e-12)
    assert 0.0 <= get_similarity_by_overlap(y1, y3) <= 1.0


def test_similarity_by_overlap_shape_mismatch():
    with pytest.raises(ValueError, match="same shape"):
        get_similarity_by_overlap(np.array([1.0, 2.0]), np.array([1.0]))
