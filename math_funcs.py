import numpy as np

from collections.abc import Iterable


def clean_num_error(values, tol=1e-10):
    """Zero out real or imaginary parts of eigenvalues within numerical tolerance.

    Args:
        values (np.ndarray): complex eigenvalues
        tol (float): tolerance threshold

    Returns:
        np.ndarray: cleaned eigenvalues
    """

    if isinstance(values, Iterable):
        values = values.copy()
        values.real[np.abs(values.real) < tol] = 0.0
        values.imag[np.abs(values.imag) < tol] = 0.0

    else:
        if np.abs(values.real) < tol:
            values = 1j * values.imag
        if np.abs(values.imag) < tol:
            values = values.real

    return values
