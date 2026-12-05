"""
extractor.py — Blind DCT-domain watermark extraction.

IMPORTANT: The extraction API does NOT accept original audio or original
DCT coefficients. It works only from the watermarked audio + shared key +
agreed parameters.

Algorithm (per bit, for pair (i, j)):
  a = |C[i]|, b = |C[j]|
  Extract 1 if a > b, else 0.
  Confidence = |a - b|  (larger == more reliable)

  If |a - b| < confidence_threshold, the bit is marked as an erasure.
  Erasures are counted as errors in BER calculations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class BitResult:
    """Extraction result for one bit."""
    bit: int                        # Extracted bit (0 or 1)
    confidence: float               # |a - b|
    is_erasure: bool                # True if confidence < threshold
    frame_idx: int
    pair: Tuple[int, int]


@dataclass
class ExtractReport:
    """Aggregate extraction report for a full payload."""
    n_bits: int
    n_erasures: int
    payload: List[int]              # Extracted bits (erasures counted as 0)
    bit_results: List[BitResult] = field(default_factory=list)

    @property
    def erasure_rate(self) -> float:
        return self.n_erasures / self.n_bits if self.n_bits > 0 else 0.0

    def payload_str(self) -> str:
        return "".join(str(b) for b in self.payload)


def extract_bit_from_frame(
    coeffs: np.ndarray,
    pair: Tuple[int, int],
    frame_idx: int = 0,
    confidence_threshold: float = 0.0,
) -> BitResult:
    """
    Extract one watermark bit from DCT coefficients.

    Parameters
    ----------
    coeffs : np.ndarray, dtype=float64
        DCT-II coefficients for one frame. Must NOT be original/unwatermarked.
    pair : (int, int)
        Coefficient indices (i, j).
    frame_idx : int
        Frame index for reporting only.
    confidence_threshold : float
        Minimum |a - b| to count as a confident extraction.
        Values below this are marked as erasures.

    Returns
    -------
    BitResult
    """
    # NOTE: This function intentionally has no parameter for original audio
    # or original coefficients. Any attempt to add such a parameter violates
    # the blind extraction requirement.

    i, j = pair
    a = abs(coeffs[i])
    b = abs(coeffs[j])
    confidence = abs(a - b)
    bit = 1 if a > b else 0
    is_erasure = confidence < confidence_threshold

    return BitResult(
        bit=bit,
        confidence=confidence,
        is_erasure=is_erasure,
        frame_idx=frame_idx,
        pair=pair,
    )


def extract_payload(
    frames: list,
    pairs: list,
    n_bits: int,
    confidence_threshold: float = 0.0,
    dct_fn=None,
) -> ExtractReport:
    """
    Extract a full binary payload from watermarked audio frames.

    Parameters
    ----------
    frames : list of np.ndarray
        Time-domain audio frames (watermarked). Must NOT include original audio.
    pairs : list of (int, int)
        Coefficient pairs (must match embedding configuration exactly).
    n_bits : int
        Expected payload length in bits.
    confidence_threshold : float
        Erasure threshold (0.0 = always extract, never erase).
    dct_fn : callable, optional
        DCT function. Defaults to transforms.dct2.

    Returns
    -------
    ExtractReport
    """
    from .transforms import dct2  # late import

    if dct_fn is None:
        dct_fn = dct2

    if len(pairs) != n_bits:
        raise ValueError(
            f"len(pairs)={len(pairs)} must equal n_bits={n_bits}."
        )
    if n_bits > len(frames):
        raise ValueError(
            f"Payload expects {n_bits} bits but only {len(frames)} frames available."
        )

    bit_results: List[BitResult] = []
    payload: List[int] = []
    n_erasures = 0

    for idx in range(n_bits):
        coeffs = dct_fn(frames[idx])
        result = extract_bit_from_frame(
            coeffs, pairs[idx], frame_idx=idx,
            confidence_threshold=confidence_threshold,
        )
        bit_results.append(result)
        payload.append(result.bit)
        if result.is_erasure:
            n_erasures += 1

    return ExtractReport(
        n_bits=n_bits,
        n_erasures=n_erasures,
        payload=payload,
        bit_results=bit_results,
    )


def decode_repeated_report(
    raw_report: ExtractReport,
    n_bits: int,
    repetitions: int = 1,
) -> ExtractReport:
    """
    Collapse a repetition-coded ExtractReport via per-bit majority voting.

    Non-erased copies vote first; exact ties are broken by summed confidence.
    """
    if repetitions < 1:
        raise ValueError(f"repetitions must be >= 1, got {repetitions}.")
    if repetitions == 1:
        return raw_report

    expected_len = n_bits * repetitions
    if len(raw_report.bit_results) != expected_len:
        raise ValueError(
            f"Expected {expected_len} bit results ({n_bits} x {repetitions}), "
            f"got {len(raw_report.bit_results)}."
        )

    voted_results: List[BitResult] = []
    voted_payload: List[int] = []
    n_erasures = 0

    for i in range(n_bits):
        copies = [raw_report.bit_results[i + r * n_bits] for r in range(repetitions)]
        valid = [c for c in copies if not c.is_erasure]
        mean_conf = float(np.mean([c.confidence for c in copies]))

        if not valid:
            bit = 0
            is_erasure = True
            n_erasures += 1
        else:
            ones = sum(1 for c in valid if c.bit == 1)
            zeros = len(valid) - ones
            if ones != zeros:
                bit = 1 if ones > zeros else 0
            else:
                conf_1 = sum(c.confidence for c in valid if c.bit == 1)
                conf_0 = sum(c.confidence for c in valid if c.bit == 0)
                bit = 1 if conf_1 > conf_0 else 0
            is_erasure = False

        voted_payload.append(bit)
        voted_results.append(
            BitResult(
                bit=bit,
                confidence=mean_conf,
                is_erasure=is_erasure,
                frame_idx=copies[0].frame_idx,
                pair=copies[0].pair,
            )
        )

    return ExtractReport(
        n_bits=n_bits,
        n_erasures=n_erasures,
        payload=voted_payload,
        bit_results=voted_results,
    )
