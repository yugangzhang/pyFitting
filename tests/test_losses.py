import numpy as np
import pytest

from pyFitting import Chi2Loss, CorrelationLoss, HybridLoss, MSELoss, OverlapLoss


def test_mse_loss_zero_for_exact_match():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    loss = MSELoss(use_log=False)
    assert loss.compute(y, y) == pytest.approx(0.0)


def test_mse_loss_weighted_changes_value():
    y_data = np.array([1.0, 2.0, 3.0])
    y_model = np.array([0.0, 2.0, 4.0])
    base = MSELoss().compute(y_data, y_model)
    weighted = MSELoss().compute(y_data, y_model, weights=np.array([10.0, 1.0, 1.0]))
    assert weighted > base


def test_mse_loss_log_space_finite():
    y_data = np.array([0.1, 1.0, 10.0])
    y_model = np.array([0.2, 0.8, 11.0])
    value = MSELoss(use_log=True).compute(y_data, y_model)
    assert np.isfinite(value)
    assert value >= 0


def test_chi2_loss_nonnegative():
    y_data = np.array([1.0, 2.0, 3.0])
    y_model = np.array([0.8, 2.1, 2.8])
    value = Chi2Loss().compute(y_data, y_model)
    assert value >= 0


def test_chi2_loss_with_weights():
    y_data = np.array([1.0, 2.0, 3.0])
    y_model = np.array([1.1, 1.8, 3.2])
    weights = np.array([1.0, 4.0, 9.0])
    value = Chi2Loss(use_log=False).compute(y_data, y_model, weights=weights)
    assert value >= 0
    assert np.isfinite(value)


def test_correlation_loss_identical_and_inverted():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    identical = CorrelationLoss(use_log=False).compute(y, y)
    inverted = CorrelationLoss(use_log=False).compute(y, -y)
    assert identical == pytest.approx(-1.0, abs=1e-12)
    assert inverted == pytest.approx(1.0, abs=1e-12)


def test_overlap_loss_identical_is_minus_one():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    value = OverlapLoss(use_log=False).compute(y, y)
    assert value == pytest.approx(-1.0, abs=1e-12)


def test_overlap_loss_with_weights_finite():
    y_data = np.array([1.0, 2.0, 3.0])
    y_model = np.array([1.2, 1.9, 3.1])
    weights = np.array([1.0, 2.0, 1.0])
    value = OverlapLoss(use_log=False).compute(y_data, y_model, weights=weights)
    assert np.isfinite(value)


def test_hybrid_loss_alpha_one_matches_correlation_loss():
    y_data = np.array([1.0, 2.0, 3.0, 4.0])
    y_model = np.array([0.9, 2.1, 2.8, 4.2])
    corr = CorrelationLoss(use_log=False).compute(y_data, y_model)
    hybrid = HybridLoss(alpha=1.0, use_log=False).compute(y_data, y_model)
    assert hybrid == pytest.approx(corr, rel=1e-12)
