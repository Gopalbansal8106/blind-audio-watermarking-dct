"""
transforms.py — DCT-II and IDCT-II wrappers.

Convention (documented here and in tests):
  - scipy.fft.dct(x, type=2, norm='ortho') is used for DCT-II.
  - scipy.fft.idct(x, type=2, norm='ortho') is used for IDCT-II.
  - The 'ortho' normalisation makes the transform orthonormal:
      IDCT(DCT(x)) == x  within floating-point tolerance (~1e-12).
  - Input and output are always float64.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dct, idct


def dct2(frame: np.ndarray) -> np.ndarray:
    """
    Apply DCT-II (with orthonormal normalisation) to a 1-D frame.

    Parameters
    ----------
    frame : np.ndarray, dtype=float64, shape=(N,)

    Returns
    -------
    coeffs : np.ndarray, dtype=float64, shape=(N,)
        DCT-II coefficients.
    """
    if frame.ndim != 1:
        raise ValueError(f"Expected 1-D frame, got shape {frame.shape}.")
    return dct(frame.astype(np.float64), type=2, norm="ortho")


def idct2(coeffs: np.ndarray) -> np.ndarray:
    """
    Apply IDCT-II (with orthonormal normalisation) to a 1-D coefficient array.

    Parameters
    ----------
    coeffs : np.ndarray, dtype=float64, shape=(N,)

    Returns
    -------
    frame : np.ndarray, dtype=float64, shape=(N,)
        Reconstructed time-domain samples.
    """
    if coeffs.ndim != 1:
        raise ValueError(f"Expected 1-D coefficients, got shape {coeffs.shape}.")
    return idct(coeffs.astype(np.float64), type=2, norm="ortho")
