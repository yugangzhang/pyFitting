import numpy as np
import pytest

from pyFitting import ArrayData
from pyFitting.data import DataSmoother, quick_smooth


def test_array_data_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="same shape"):
        ArrayData(x=[0.0, 1.0], y=[1.0])


def test_array_data_default_mask_keeps_only_finite_values():
    data = ArrayData(
        x=[0.0, 1.0, 2.0, np.inf, 4.0],
        y=[1.0, 0.0, -1.0, 2.0, np.nan],
    )
    assert np.array_equal(data.get_x(), np.array([0.0, 1.0, 2.0]))
    assert np.array_equal(data.get_y(), np.array([1.0, 0.0, -1.0]))


def test_array_data_mask_and_weights():
    x = np.arange(5.0)
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    weights = np.array([1.0, 0.5, 2.0, 1.5, 1.0])
    mask = np.array([True, False, True, True, False])

    data = ArrayData(x=x, y=y, weights=weights, mask=mask)
    assert np.array_equal(data.get_x(), np.array([0.0, 2.0, 3.0]))
    assert np.array_equal(data.get_y(), np.array([1.0, 3.0, 4.0]))
    assert np.array_equal(data.get_weights(), np.array([1.0, 2.0, 1.5]))


def test_array_data_set_mask_validates_shape():
    data = ArrayData(x=[0, 1, 2], y=[1, 2, 3])
    with pytest.raises(ValueError, match="same shape"):
        data.set_mask(np.array([True, False]))


def test_array_data_apply_range_mask():
    x = np.linspace(0.0, 10.0, 11)
    y = np.linspace(1.0, 2.0, 11)
    data = ArrayData(x, y)

    data.apply_range_mask(x_min=2.0, x_max=8.0)
    assert np.array_equal(data.get_x(), np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))


def test_array_data_transform_round_trip():
    x = np.linspace(1.0, 10.0, 10)
    y = np.linspace(1.0, 5.0, 10)
    data = ArrayData(x, y)

    data_log = data.transform("log")
    assert data_log.space == "log"
    assert np.allclose(data_log.get_x(), data.get_x())
    assert np.allclose(data_log.get_y(), np.log(y))

    back_to_linear = data_log.transform("linear")
    assert back_to_linear.space == "linear"
    assert np.allclose(back_to_linear.get_y(), y)


def test_array_data_transform_log_log():
    x = np.linspace(1.0, 10.0, 10)
    y = np.linspace(2.0, 6.0, 10)
    data = ArrayData(x, y)
    data_loglog = data.transform("log_log")

    assert data_loglog.space == "log_log"
    assert np.allclose(data_loglog.get_x(), np.log(x))
    assert np.allclose(data_loglog.get_y(), np.log(y))


def test_array_data_transform_unknown_space():
    data = ArrayData(x=[0.0, 1.0], y=[1.0, 2.0])
    with pytest.raises(ValueError, match="Unknown space"):
        data.transform("bad_space")


@pytest.mark.parametrize("method", DataSmoother.METHODS)
def test_data_smoother_methods_keep_shape(method):
    x = np.linspace(0.0, 5.0, 100)
    y = np.sin(x) + 0.1 * np.random.default_rng(0).normal(size=x.shape)
    smoother = DataSmoother(method=method)
    y_smooth = smoother.smooth(x, y)
    assert y_smooth.shape == y.shape


def test_quick_smooth_log_space_returns_positive():
    x = np.linspace(0.1, 10.0, 80)
    y = 5.0 * x ** (-2.0)
    y_smooth = quick_smooth(x, y, method="savgol", log_space=True)
    assert np.all(np.isfinite(y_smooth))
    assert np.all(y_smooth > 0)
