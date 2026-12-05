"""
metrics.py — SNR, BER, and Normalised Correlation (NC) for watermark evaluation.

All functions in this module require the REFERENCE payload (original bits).
They are for EVALUATION ONLY and must never be called inside the extractor.

Formulas (documented):
  SNR (dB): 10 * log10( sum(x^2) / sum((x - y)^2) )
      where x = original samples, y = watermarked samples.
      If noise power is zero (identical signals), returns +inf.
      If signal power is zero (silence), returns NaN and logs a warning.

  BER: count(reference_bit != extracted_bit) / n_bits
      Erasures are counted as errors.

  NC (Normalised Correlation, bipolar form):
      NC = (1/N) * sum_i( (2*r_i - 1) * (2*e_i - 1) )
      where r_i, e_i in {0, 1}.
      Maps {0,1} -> {-1,+1} before computing dot product.
      Ranges from -1 (all bits flipped) to +1 (perfect match).
      A value of 0 means random agreement.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np


def snr_db(original: np.ndarray, watermarked: np.ndarray) -> float:
    """
    Compute Signal-to-Noise Ratio (dB) between original and watermarked audio.

    Parameters
    ----------
    original : np.ndarray, dtype=float64
        Original (unwatermarked) audio samples.
    watermarked : np.ndarray, dtype=float64
        Watermarked audio samples (must be same length as original).

    Returns
    -------
    snr : float
        SNR in dB. Returns float('inf') if signals are identical.
        Returns float('nan') if original is silence (zero power).
    """
    if len(original) != len(watermarked):
        raise ValueError(
            f"Length mismatch: original={len(original)}, "
            f"watermarked={len(watermarked)}."
        )

    signal_power = np.sum(original.astype(np.float64) ** 2)
    noise_power = np.sum((original.astype(np.float64) - watermarked.astype(np.float64)) ** 2)

    if signal_power == 0.0:
        warnings.warn(
            "SNR computation: original signal is silence (zero power). "
            "Returning NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan")

    if noise_power == 0.0:
        return float("inf")

    return 10.0 * np.log10(signal_power / noise_power)


def ber(
    reference: Sequence[int],
    extracted: Sequence[int],
    erasure_mask: Optional[Sequence[bool]] = None,
) -> float:
    """
    Compute Bit Error Rate.

    Parameters
    ----------
    reference : sequence of int (0 or 1)
        Original payload bits (evaluation use only).
    extracted : sequence of int (0 or 1)
        Bits recovered by the extractor.
    erasure_mask : sequence of bool, optional
        Boolean flags indicating erased (low-confidence) bits. When provided,
        any bit marked as an erasure counts as an error regardless of its
        fallback value.

    Returns
    -------
    ber_value : float
        Fraction of bits that differ or were erased. Range [0.0, 1.0].
        0.0 = perfect recovery; 1.0 = all bits wrong/erased.
    """
    ref = list(reference)
    ext = list(extracted)

    if len(ref) != len(ext):
        raise ValueError(
            f"Length mismatch: reference={len(ref)}, extracted={len(ext)}."
        )
    if len(ref) == 0:
        raise ValueError("Empty payload: cannot compute BER.")

    if erasure_mask is not None:
        mask = list(erasure_mask)
        if len(mask) != len(ref):
            raise ValueError(
                f"Length mismatch: reference={len(ref)}, erasure_mask={len(mask)}."
            )
        errors = sum(bool(erased) or (r != e) for r, e, erased in zip(ref, ext, mask))
    else:
        errors = sum(r != e for r, e in zip(ref, ext))
    return errors / len(ref)


def normalized_correlation(
    reference: Sequence[int],
    extracted: Sequence[int],
) -> float:
    """
    Compute Normalised Correlation (NC) for binary payloads.

    Formula: NC = (1/N) * sum_i( (2*r_i - 1) * (2*e_i - 1) )
    Interpretation:
      +1.0 : perfect match
       0.0 : random (chance) agreement
      -1.0 : all bits flipped (inverted watermark)

    Parameters
    ----------
    reference : sequence of int (0 or 1)
    extracted : sequence of int (0 or 1)

    Returns
    -------
    nc : float in [-1, 1]
    """
    ref = np.array(list(reference), dtype=np.float64)
    ext = np.array(list(extracted), dtype=np.float64)

    if len(ref) != len(ext):
        raise ValueError(
            f"Length mismatch: reference={len(ref)}, extracted={len(ext)}."
        )
    if len(ref) == 0:
        raise ValueError("Empty payload: cannot compute NC.")

    # Map {0,1} -> {-1, +1}
    r_bipolar = 2.0 * ref - 1.0
    e_bipolar = 2.0 * ext - 1.0

    return float(np.mean(r_bipolar * e_bipolar))


def compute_all_metrics(
    original: np.ndarray,
    watermarked: np.ndarray,
    reference_bits: Sequence[int],
    extracted_bits: Sequence[int],
    erasure_mask: Optional[Sequence[bool]] = None,
) -> dict:
    """
    Compute SNR, BER, and NC together and return as a dictionary.

    Parameters
    ----------
    original : np.ndarray
        Original audio.
    watermarked : np.ndarray
        Watermarked (or attacked) audio (same length).
    reference_bits : sequence of int
        True payload bits (evaluation only).
    extracted_bits : sequence of int
        Bits recovered by the extractor.
    erasure_mask : sequence of bool, optional
        Optional erasure flags so erased bits count as BER errors.

    Returns
    -------
    metrics : dict with keys 'snr_db', 'ber', 'nc'
    """
    return {
        "snr_db": snr_db(original, watermarked),
        "ber": ber(reference_bits, extracted_bits, erasure_mask=erasure_mask),
        "nc": normalized_correlation(reference_bits, extracted_bits),
    }
