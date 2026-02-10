# API Reference

This document summarizes the public API and expected behavior of core `pyFitting` components.

## Top-Level Imports

```python
from pyFitting import (
    Fitter,
    ArrayData,
    BaseModel,
    GaussianModel,
    ExponentialModel,
    LinearModel,
    PowerLawModel,
    PolynomialModel,
    MSELoss,
    Chi2Loss,
    CorrelationLoss,
    HybridLoss,
    OverlapLoss,
    LocalOptimizer,
    compare_optimizers,
    StandardEvaluator,
    FitResult,
)
```

Global optimizers are available from the optimizers package:

```python
from pyFitting.optimizers import GlobalOptimizer, HybridOptimizer, MultiStartOptimizer
```

## Data

### `ArrayData`

`ArrayData(x, y, y_errors=None, weights=None, mask=None, _space='linear')`

Responsibilities:
- stores and validates input arrays
- applies boolean masks to `get_x()`, `get_y()`, `get_weights()`
- supports transforms across spaces: `linear`, `log`, `log_log`

Key methods:
- `get_x() -> np.ndarray`
- `get_y() -> np.ndarray`
- `get_weights() -> Optional[np.ndarray]`
- `get_mask() -> np.ndarray`
- `set_mask(mask)`
- `apply_range_mask(x_min=None, x_max=None)`
- `transform(space: str) -> ArrayData`

Notes:
- Default mask keeps finite points.
- `transform('log')` transforms `y`; `transform('log_log')` transforms both `x` and `y`.

## Smoothing utilities (`pyFitting.data`)

- `DataSmoother(method='savgol')`
- `quick_smooth(x, y, method='savgol', log_space=False, **kwargs)`
- `compare_smoothers(x, y, methods=None, log_space=False, **kwargs)`

Supported methods:
- `gaussian`
- `savgol`
- `spline`
- `moving_average`
- `median`

## Models

All models inherit `BaseModel` and must implement:

- `evaluate(self, x, **params)`
- `get_initial_guess(self, x, y)`

Built-ins:
- `GaussianModel`: `A`, `mu`, `sigma`, `c`
- `ExponentialModel`: `A`, `k`, `c`
- `LinearModel`: `a`, `b`
- `PowerLawModel`: `c3`, `n`
- `PolynomialModel(degree=n)`: `c0`..`cn`

Shared parameter controls (via `BaseModel`):
- `set_parameters(**params)`
- `set_bounds(**bounds)`
- `fix_parameter(name, value=None)`
- `free_parameter(name)`
- `get_parameters() -> ParameterSet`

## Losses

All losses implement:

`compute(y_data, y_model, weights=None) -> float`

Built-ins:
- `MSELoss(use_log=False)`
- `Chi2Loss(use_log=False)`
- `CorrelationLoss(use_log=True)`
- `HybridLoss(alpha=0.7, use_log=True)`
- `OverlapLoss(use_log=False)`

Interpretation:
- Lower is better for all loss functions.
- `CorrelationLoss` and `OverlapLoss` are formulated as negative objectives for minimization.

## Optimizers

### `LocalOptimizer(method='SLSQP')`

`optimize(objective, x0, bounds, **options) -> OptimizeResult`

Supported methods:
- `SLSQP`
- `L-BFGS-B`
- `TNC`
- `trust-constr`
- `Powell`
- `Nelder-Mead`
- `COBYLA`

Method-specific defaults are applied internally to avoid unsupported option warnings.

### Global/hybrid optimizers (`pyFitting.optimizers`)

- `GlobalOptimizer(method='differential_evolution')`
- `HybridOptimizer(global_method='differential_evolution', local_method='SLSQP')`
- `MultiStartOptimizer(method='SLSQP', n_starts=20)`

## Workflow

### `Fitter`

`Fitter(data, model, loss=None, optimizer=None, evaluator=None, optimizer_global=False)`

Main entrypoint:

`fit(initial_guess=None, bounds=None, verbose=False, **options) -> FitResult`

Behavior:
- uses model-generated initial guess when `initial_guess` is omitted
- applies bounds from `fit(bounds=...)` on top of existing model bounds
- preserves fixed parameter values during fit
- computes fit metrics via evaluator after optimization

## Results

### `FitResult`

Fields:
- `data`
- `parameters`
- `y_fit`
- `metrics`
- `parameter_errors`
- `covariance`
- `optimizer`
- `success`
- `message`
- `nfev`
- `nit`
- `metadata`

Helpers:
- `summary(verbose=True)`
- `to_dict()`
- `to_dataframe()`
- `get_residuals(relative=False)`
- `get_relative_residuals_percent()`

## Utilities

- `get_ab_correlation(a, b)`
- `get_similarity_by_overlap(y1, y2)`

Both are used internally by evaluation/loss modules and can be used directly for analysis.
