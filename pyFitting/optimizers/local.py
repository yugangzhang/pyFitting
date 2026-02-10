"""
pyFitting.optimizers.local - Local Optimization Methods

This module provides local optimization algorithms using scipy.optimize.
"""

from typing import Callable, List, Tuple, Optional, Dict, Any
import numpy as np
#from scipy.optimize import minimize
from scipy.optimize import  minimize, differential_evolution, basinhopping, dual_annealing, shgo

from pyFitting.core.interfaces import IOptimizer
from pyFitting.core.types import OptimizeResult


__all__ = ['LocalOptimizer']

"""
pyFitting.optimizers.global - Global Optimization Methods
"""

class LocalOptimizer(IOptimizer):
    """
    Local optimization using scipy.optimize.minimize.
    
    Supports various methods: SLSQP, L-BFGS-B, Powell, TNC, trust-constr, etc.
    
    Parameters:
    -----------
    method : str
        Optimization method (see scipy.optimize.minimize)
        Recommended: 'SLSQP' (robust, good for most problems)
    
    Examples:
    ---------
    >>> optimizer = LocalOptimizer('SLSQP')
    >>> result = optimizer.optimize(objective, x0, bounds)
    """
    
    # Available methods
    METHODS = [
        'SLSQP',        # Sequential Least Squares (recommended)
        'L-BFGS-B',     # L-BFGS with bounds (fast but less robust)
        'TNC',          # Truncated Newton
        'trust-constr', # Trust-region (most robust)
        'Powell',       # Powell's method (derivative-free)
        'Nelder-Mead',  # Simplex method (derivative-free)
        'COBYLA'        # Constrained optimization
    ]
    
    def __init__(self, method: str = 'SLSQP'):
        """
        Initialize local optimizer.
        
        Parameters:
        -----------
        method : str
            Optimization method
        """
        if method not in self.METHODS:
            raise ValueError(f"Unknown method '{method}'. Available: {self.METHODS}")
        
        self.method = method
    
    def optimize(self,
                 objective: Callable,
                 x0: np.ndarray,
                 bounds: List[Tuple[float, float]],
                 **options) -> OptimizeResult:
        """
        Run local optimization.
        
        Parameters:
        -----------
        objective : callable
            Objective function to minimize, signature: f(x) -> float
        x0 : np.ndarray
            Initial parameter guess
        bounds : list of tuples
            Parameter bounds [(low, high), ...]
        **options : dict
            Additional options for scipy.optimize.minimize
        
        Returns:
        --------
        OptimizeResult : optimization result
        """
        # Method-specific defaults to avoid passing unsupported options to scipy.
        method_defaults = {
            'SLSQP': {'maxiter': 1000, 'ftol': 1e-9, 'disp': False},
            'L-BFGS-B': {'maxiter': 1000, 'ftol': 1e-9, 'disp': False},
            'TNC': {'maxfun': 1000, 'ftol': 1e-9, 'disp': False},
            'trust-constr': {'maxiter': 1000, 'gtol': 1e-9, 'xtol': 1e-9, 'disp': False},
            'Powell': {'maxiter': 1000, 'ftol': 1e-9, 'disp': False},
            'Nelder-Mead': {'maxiter': 1000, 'xatol': 1e-9, 'fatol': 1e-9, 'disp': False},
            'COBYLA': {'maxiter': 1000, 'tol': 1e-6, 'disp': False},
        }

        default_options = method_defaults.get(self.method, {'disp': False}).copy()

        # Normalize common aliases.
        if self.method == 'TNC' and 'maxiter' in options and 'maxfun' not in options:
            options['maxfun'] = options.pop('maxiter')
        if self.method == 'trust-constr' and 'ftol' in options:
            ftol = options.pop('ftol')
            options.setdefault('gtol', ftol)
            options.setdefault('xtol', ftol)

        # Allow explicit scipy-style options dict while keeping backward compatibility.
        scipy_options = options.pop('options', None)
        if scipy_options:
            default_options.update(scipy_options)

        default_options.update(options)
        
        # Run optimization
        result = minimize(
            objective,
            x0,
            method=self.method,
            bounds=bounds,
            options=default_options
        )
        
        # Convert to our result type
        return OptimizeResult(
            x=result.x,
            fun=float(result.fun),
            success=bool(result.success),
            message=str(result.message),
            nfev=int(result.nfev),
            nit=int(getattr(result, 'nit', 0))
        )
    
    def __repr__(self) -> str:
        return f"LocalOptimizer(method='{self.method}')"


def compare_optimizers(objective: Callable,
                      x0: np.ndarray,
                      bounds: List[Tuple[float, float]],
                      methods: Optional[List[str]] = None,
                      **options) -> Dict[str, OptimizeResult]:
    """
    Compare multiple optimization methods.
    
    Parameters:
    -----------
    objective : callable
        Objective function
    x0 : np.ndarray
        Initial guess
    bounds : list of tuples
        Parameter bounds
    methods : list of str, optional
        Methods to compare (default: ['SLSQP', 'L-BFGS-B', 'Powell'])
    **options : dict
        Options passed to optimizers
    
    Returns:
    --------
    Dict[str, OptimizeResult] : results for each method
    """
    if methods is None:
        methods = ['SLSQP', 'trust-constr', 'Powell']
    
    results = {}
    for method in methods:
        try:
            optimizer = LocalOptimizer(method)
            result = optimizer.optimize(objective, x0, bounds, **options)
            results[method] = result
        except Exception as e:
            print(f"Method {method} failed: {e}")
    
    return results
