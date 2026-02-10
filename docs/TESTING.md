# Testing Strategy

This project uses `pytest` for unit and integration-style coverage of core fitting functionality.

## Run Tests

```bash
pytest -q
```

For verbose output:

```bash
pytest -vv
```

## Test Coverage Scope

The test suite targets essential package behavior across these areas:

1. Data handling
- `ArrayData` validation, masking, weighting, transforms
- range masking and custom mask updates

2. Models and parameters
- built-in model initial-guess generation
- parameter fixing/freeing and bounds handling

3. Loss functions
- numerical behavior of `MSELoss`, `Chi2Loss`, `CorrelationLoss`, `HybridLoss`, `OverlapLoss`
- weighted and log-space scenarios

4. Optimizers
- `LocalOptimizer` convergence across representative methods
- `compare_optimizers` output contracts

5. Fitter workflow
- end-to-end fit success on synthetic datasets
- bounds, fixed parameters, custom loss, optimizer options
- metrics and result object integrity

6. Result and utility APIs
- `FitResult` conversion helpers and residual methods
- utility similarity/correlation functions

7. Regressions
- fixed parameters preserved during fitting
- default data mask behavior for finite non-positive values
- optimizer option warnings not emitted for supported method defaults

## Design Principles for Tests

- deterministic synthetic data (`numpy.random.default_rng(seed)`) to avoid flaky tests
- robust tolerances for numerical optimization (`pytest.approx` with practical bounds)
- fast runtime by limiting dimensionality and optimizer iterations
- explicit assertions on API contracts, not only nominal success

## When Adding New Features

Add tests in the nearest module-oriented file under `tests/`:

- `tests/test_data_*.py` for data layer
- `tests/test_models_*.py` for model behavior
- `tests/test_losses_*.py` for loss logic
- `tests/test_fitter_*.py` for workflow orchestration

Every bug fix should include a regression test reproducing the original failure mode.
