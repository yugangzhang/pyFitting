"""
pyFitting.models.common - Common Models

This module provides commonly used models like Gaussian, Exponential, Polynomial, etc.
"""

import numpy as np
from typing import Dict
from scipy.signal import find_peaks

from pyFitting.models.base import BaseModel


__all__ = [
    'GaussianModel',
    'LorentzianModel',
    'PseudoVoigtModel',
    'MultiPeakModel',
    'DoubleGaussianModel',
    'ExponentialModel',
    'LinearModel',
    'PowerLawModel',
    'PolynomialModel'
]


_EPS = 1e-12


def _safe_width(width: float) -> float:
    """Force widths to be positive and non-zero."""
    return max(abs(float(width)), _EPS)


def _gaussian_profile(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    sigma = _safe_width(sigma)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _lorentzian_profile(x: np.ndarray, mu: float, gamma: float) -> np.ndarray:
    gamma = _safe_width(gamma)
    return 1.0 / (1.0 + ((x - mu) / gamma) ** 2)


def _pseudo_voigt_profile(x: np.ndarray, mu: float, width: float, eta: float) -> np.ndarray:
    eta = float(np.clip(eta, 0.0, 1.0))
    g = _gaussian_profile(x, mu, width)
    l = _lorentzian_profile(x, mu, width)
    return eta * l + (1.0 - eta) * g


def _single_peak_guess(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Estimate robust single-peak parameters."""
    idx_max = int(np.argmax(y))
    baseline = float(np.percentile(y, 10))
    peak = float(y[idx_max])
    amplitude = max(peak - baseline, _EPS)
    center = float(x[idx_max])

    x_span = max(float(np.max(x) - np.min(x)), _EPS)
    half_level = baseline + 0.5 * amplitude
    above_half = y > half_level
    if np.any(above_half):
        fwhm = float(np.ptp(x[above_half]))
    else:
        fwhm = x_span / 10.0
    sigma = max(fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0))), x_span / 1000.0, _EPS)

    return {'A': amplitude, 'mu': center, 'sigma': sigma, 'c': baseline}


class GaussianModel(BaseModel):
    """
    Gaussian (normal) distribution model.
    
    Model: y = A * exp(-0.5 * ((x - mu) / sigma)^2) + c
    
    Parameters:
    -----------
    A : amplitude
    mu : center
    sigma : width
    c : offset
    """
    
    def evaluate(self, x: np.ndarray, A: float, mu: float, 
                sigma: float, c: float = 0.0) -> np.ndarray:
        return A * _gaussian_profile(x, mu, sigma) + c
    
    def get_initial_guess(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        return _single_peak_guess(x, y)


class LorentzianModel(BaseModel):
    """
    Lorentzian peak model.

    Model: y = A / (1 + ((x - mu)/gamma)^2) + c
    """

    def evaluate(self, x: np.ndarray, A: float, mu: float,
                 gamma: float, c: float = 0.0) -> np.ndarray:
        return A * _lorentzian_profile(x, mu, gamma) + c

    def get_initial_guess(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        guess = _single_peak_guess(x, y)
        # Convert sigma-like width guess to gamma-like scale.
        guess['gamma'] = max(guess.pop('sigma') * np.sqrt(2.0 * np.log(2.0)), _EPS)
        return guess


class PseudoVoigtModel(BaseModel):
    """
    Pseudo-Voigt peak model (Gaussian-Lorentzian mixture).

    Model: y = A * [eta*L(x) + (1-eta)*G(x)] + c
    """

    def evaluate(self, x: np.ndarray, A: float, mu: float,
                 w: float, eta: float = 0.5, c: float = 0.0) -> np.ndarray:
        return A * _pseudo_voigt_profile(x, mu, w, eta) + c

    def get_initial_guess(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        guess = _single_peak_guess(x, y)
        return {
            'A': guess['A'],
            'mu': guess['mu'],
            'w': guess['sigma'],
            'eta': 0.5,
            'c': guess['c'],
        }


class MultiPeakModel(BaseModel):
    """
    Multi-peak model with shared shape type.

    Parameters:
    -----------
    n_peaks : int
        Number of peaks.
    shape : str
        One of ``gaussian``, ``lorentzian``, ``pseudo_voigt``.

    Parameter convention:
    ---------------------
    - Baseline: ``c``
    - Peak i (1-indexed): ``Ai``, ``mui``, ``wi``
    - For pseudo-Voigt only: ``etai``
    """

    SUPPORTED_SHAPES = {'gaussian', 'lorentzian', 'pseudo_voigt'}

    def __init__(self, n_peaks: int = 1, shape: str = 'gaussian'):
        super().__init__()
        n_peaks = int(n_peaks)
        if n_peaks < 1:
            raise ValueError("n_peaks must be >= 1")
        shape = str(shape).lower().strip()
        if shape not in self.SUPPORTED_SHAPES:
            raise ValueError(
                f"Unsupported shape '{shape}'. Expected one of {sorted(self.SUPPORTED_SHAPES)}."
            )
        self.n_peaks = n_peaks
        self.shape = shape

    def _peak_profile(self, x: np.ndarray, mu: float, width: float, eta: float = 0.5) -> np.ndarray:
        if self.shape == 'gaussian':
            return _gaussian_profile(x, mu, width)
        if self.shape == 'lorentzian':
            return _lorentzian_profile(x, mu, width)
        return _pseudo_voigt_profile(x, mu, width, eta)

    def evaluate(self, x: np.ndarray, c: float = 0.0, **params) -> np.ndarray:
        y = np.full_like(x, float(c), dtype=float)
        for i in range(1, self.n_peaks + 1):
            amp = float(params.get(f'A{i}', 0.0))
            center = float(params.get(f'mu{i}', 0.0))
            width = _safe_width(params.get(f'w{i}', 1.0))
            eta = float(params.get(f'eta{i}', 0.5))
            y += amp * self._peak_profile(x, center, width, eta=eta)
        return y

    def get_initial_guess(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        baseline = float(np.percentile(y, 10))
        y_corr = y - baseline
        amp_scale = max(float(np.ptp(y_corr)), _EPS)
        x_span = max(float(np.max(x) - np.min(x)), _EPS)
        width_guess = max(x_span / (12.0 * self.n_peaks), x_span / 1000.0, _EPS)

        prominence = max(0.05 * amp_scale, _EPS)
        peaks, props = find_peaks(y_corr, prominence=prominence)

        selected = []
        if len(peaks) > 0:
            prominences = props.get('prominences', np.ones_like(peaks, dtype=float))
            top_idx = np.argsort(prominences)[-self.n_peaks:]
            selected = [int(idx) for idx in peaks[top_idx]]

        if len(selected) < self.n_peaks:
            fallback = np.linspace(0, len(x) - 1, self.n_peaks + 2, dtype=int)[1:-1]
            for idx in fallback:
                if len(selected) >= self.n_peaks:
                    break
                if int(idx) not in selected:
                    selected.append(int(idx))

        selected = sorted(selected)[:self.n_peaks]

        guess = {'c': baseline}
        for i, idx in enumerate(selected, start=1):
            guess[f'A{i}'] = max(float(y_corr[idx]), 0.1 * amp_scale)
            guess[f'mu{i}'] = float(x[idx])
            guess[f'w{i}'] = width_guess
            if self.shape == 'pseudo_voigt':
                guess[f'eta{i}'] = 0.5

        return guess

    def __repr__(self) -> str:
        return f"MultiPeakModel(n_peaks={self.n_peaks}, shape='{self.shape}')"


class ExponentialModel(BaseModel):
    """
    Exponential decay model.
    
    Model: y = A * exp(-k * x) + c
    
    Parameters:
    -----------
    A : amplitude
    k : decay rate
    c : offset
    """
    
    def evaluate(self, x: np.ndarray, A: float, k: float, c: float = 0.0) -> np.ndarray:
        return A * np.exp(-k * x) + c
    
    def get_initial_guess(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        A = y.max() - y.min()
        c = y.min()
        
        # Estimate decay rate from half-life
        y_mid = (y.max() + y.min()) / 2
        idx = np.argmin(np.abs(y - y_mid))
        if idx > 0:
            k = np.log(2) / x[idx]
        else:
            k = 1.0 / (x.max() - x.min())
        
        return {'A': A, 'k': k, 'c': c}


class LinearModel(BaseModel):
    """
    Linear model.
    
    Model: y = a * x + b
    
    Parameters:
    -----------
    a : slope
    b : intercept
    """
    
    def evaluate(self, x: np.ndarray, a: float, b: float) -> np.ndarray:
        return a * x + b
    
    def get_initial_guess(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        # Use polyfit for a stable least-squares linear estimate.
        a, b = np.polyfit(x, y, 1)
        return {'a': a, 'b': b}


class PowerLawModel(BaseModel):
    """
    Power law model.
    
    Model: y = c3 * x^(-n)
    
    Useful for modeling backgrounds in scattering data (e.g., Porod law with n=4).
    
    Parameters:
    -----------
    c3 : amplitude
    n : exponent
    """
    
    def evaluate(self, x: np.ndarray, c3: float, n: float = 4.0) -> np.ndarray:
        return c3 * x**(-n)
    
    def get_initial_guess(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        # Fit in log-log space
        log_x = np.log(x + 1e-12)
        log_y = np.log(y + 1e-12)
        
        # Linear fit: log(y) = log(c3) - n * log(x)
        coeffs = np.polyfit(log_x, log_y, 1)
        n = -coeffs[0]
        log_c3 = coeffs[1]
        c3 = np.exp(log_c3)
        
        return {'c3': c3, 'n': n}


class PolynomialModel(BaseModel):
    """
    Polynomial model.
    
    Model: y = c0 + c1*x + c2*x^2 + ... + cn*x^n
    
    Parameters:
    -----------
    degree : int
        Polynomial degree
    **c0, c1, ..., cn : float
        Polynomial coefficients
    """
    
    def __init__(self, degree: int = 2):
        super().__init__()
        self.degree = degree
    
    def evaluate(self, x: np.ndarray, **params) -> np.ndarray:
        # Build coefficient array
        coeffs = np.array([params.get(f'c{i}', 0.0) for i in range(self.degree + 1)])
        return np.polyval(coeffs[::-1], x)
    
    def get_initial_guess(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        # Polynomial fit
        coeffs = np.polyfit(x, y, self.degree)
        # Reverse order (polyfit returns highest degree first)
        return {f'c{i}': float(coeffs[::-1][i]) for i in range(self.degree + 1)}




class DoubleGaussianModel(BaseModel):
    """
    Two Gaussian peaks.
    
    For complex models, data-driven initialization is ABSOLUTELY ESSENTIAL!
    """
    
    def evaluate(self, x, A1, mu1, sigma1, A2, mu2, sigma2, c):
        peak1 = A1 * _gaussian_profile(x, mu1, sigma1)
        peak2 = A2 * _gaussian_profile(x, mu2, sigma2)
        return peak1 + peak2 + c
    

    def get_initial_guess(self, x, y):
        """
        Intelligent data-driven guess for two peaks.
        
        Strategy:
        1. Find two local maxima in the data
        2. Estimate parameters for each peak
        3. Estimate baseline
        
        This is MUCH more robust than fixed defaults!
        """
        # Find baseline
        c = np.percentile(y, 10)  # 10th percentile as baseline
        
        # Find peaks in data
        peaks, properties = find_peaks(y - c, prominence=0.1 * (np.max(y) - c))
        
        if len(peaks) >= 2:
            # Sort by prominence and take top 2
            prominences = properties['prominences']
            top_peaks = peaks[np.argsort(prominences)[-2:]]
            top_peaks = np.sort(top_peaks)  # Sort by position
            
            # Peak 1
            idx1 = top_peaks[0]
            A1 = y[idx1] - c
            mu1 = x[idx1]
            sigma1 = (x[-1] - x[0]) / 20  # Rough guess
            
            # Peak 2
            idx2 = top_peaks[1]
            A2 = y[idx2] - c
            mu2 = x[idx2]
            sigma2 = (x[-1] - x[0]) / 20
            
        elif len(peaks) == 1:
            # Only one peak found, place second peak elsewhere
            idx1 = peaks[0]
            A1 = y[idx1] - c
            mu1 = x[idx1]
            sigma1 = (x[-1] - x[0]) / 20
            
            # Place second peak at 1/3 of data range away
            A2 = A1 / 2
            mu2 = mu1 + (x[-1] - x[0]) / 3
            sigma2 = sigma1
            
        else:
            # No peaks found, use data-driven fallback
            A1 = (np.max(y) - c) / 2
            A2 = A1
            mu1 = x[len(x) // 3]
            mu2 = x[2 * len(x) // 3]
            sigma1 = (x[-1] - x[0]) / 10
            sigma2 = sigma1
        
        return {
            'A1': A1, 'mu1': mu1, 'sigma1': sigma1,
            'A2': A2, 'mu2': mu2, 'sigma2': sigma2,
            'c': c
        }


    
