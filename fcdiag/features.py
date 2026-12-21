"""Two ways to describe a spectrum: a 10 x 10 matrix, or fitted circuit values."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from .simulate import FREQUENCIES_HZ

PARAMETER_NAMES = ["R0", "R1", "C1", "R2", "C2", "R3", "C3"]


def to_matrix(spectra, sigma=2):
    """Smooth 50-point spectra and arrange them as 10 x 10 matrices.

    Rows alternate between ten real values and the ten imaginary values
    measured at the same frequencies.
    """
    real = gaussian_filter1d(spectra.real, sigma, axis=1).reshape(-1, 5, 10)
    imag = gaussian_filter1d(-spectra.imag, sigma, axis=1).reshape(-1, 5, 10)
    return np.stack([real, imag], axis=2).reshape(-1, 10, 10)


def _model(log_parameters, omega):
    r0, r1, c1, r2, c2, r3, c3 = np.exp(log_parameters)
    z = r0 + sum(r / (1 + 1j * omega * r * c) for r, c in ((r1, c1), (r2, c2), (r3, c3)))
    return np.concatenate([z.real, z.imag])


def fit_circuit(spectrum, frequencies=FREQUENCIES_HZ):
    """Fit the equivalent circuit, with RC pairs ordered from slow to fast.

    The start values come from the spectrum itself, not from the simulation.
    """
    omega = 2 * np.pi * frequencies
    measured = np.concatenate([spectrum.real, spectrum.imag])
    low, high = max(spectrum.real.min(), 1e-4), max(spectrum.real.max(), 2e-4)
    r = max((high - low) / 3, 1e-4)
    start = np.log([low, r, 0.2 / r, r, 0.015 / r, r, 0.001 / r])
    fit = least_squares(lambda p: (_model(p, omega) - measured) / high, start,
                        bounds=(np.log(1e-6), np.log(1e4)), x_scale="jac", max_nfev=100)
    values = np.exp(fit.x)
    pairs = sorted(values[1:].reshape(3, 2).tolist(), key=lambda rc: -rc[0] * rc[1])
    return np.concatenate([[values[0]], np.ravel(pairs)])


def circuit_features(spectra, current):
    """Log circuit values and current, one row per spectrum."""
    fitted = np.array([fit_circuit(spectrum) for spectrum in spectra])
    return np.column_stack([np.log(fitted), current])
