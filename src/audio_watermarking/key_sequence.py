"""
key_sequence.py — Deterministic PRNG-based DCT coefficient-pair generation.

Design:
  - The shared key is hashed (SHA-256) to produce a 32-bit seed for
    numpy.random.default_rng (PCG64). This gives reproducible, portable
    sequences without relying on key string encoding details.
  - Pairs are drawn from the eligible band [band_low, band_high) without
    replacement within each bit, preventing index collisions or DC leakage.
  - Index 0 (DC) is always excluded, regardless of band_low.
  - The key is NEVER logged, stored, or returned by any function here.

SECURITY NOTE:
  Key-driven pair selection is not encryption. It only makes embedding
  locations less predictable to an adversary who does not know the key.
  It does not authenticate ownership or prevent watermark removal.
"""

from __future__ import annotations

import hashlib
from typing import List, Tuple

import numpy as np


class KeySequenceError(ValueError):
    """Raised when pair generation is not possible given the constraints."""


def _key_to_seed(key: str) -> int:
    """
    Derive a reproducible 32-bit integer seed from a key string via SHA-256.

    The key itself is not stored or returned.
    """
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    # Use first 8 hex chars (32 bits) to stay within numpy seed range
    return int(digest[:8], 16)


def generate_pairs(
    key: str,
    n_bits: int,
    frame_size: int,
    band_low: int = 8,
    band_high: int = 512,
) -> List[Tuple[int, int]]:
    """
    Generate a deterministic list of (index_i, index_j) DCT coefficient pairs,
    one pair per payload bit.

    Parameters
    ----------
    key : str
        Shared secret key. Used only to seed the PRNG; never stored or returned.
    n_bits : int
        Number of payload bits (= number of pairs to generate).
    frame_size : int
        DCT frame size. band_high is clamped to frame_size if larger.
    band_low : int
        Lowest eligible coefficient index (inclusive). Must be >= 1 (no DC).
    band_high : int
        Highest eligible coefficient index (exclusive).

    Returns
    -------
    pairs : list of (int, int), length n_bits
        Each tuple is a (i, j) pair with i != j, both in [band_low, band_high).

    Raises
    ------
    KeySequenceError
        If the eligible band is too narrow to generate n_bits distinct pairs,
        or if band constraints are invalid.
    """
    # --- Validate band ---
    band_low = max(band_low, 1)          # Never allow DC (index 0)
    band_high = min(band_high, frame_size)  # Cannot exceed frame size

    if band_low >= band_high:
        raise KeySequenceError(
            f"Eligible band [{band_low}, {band_high}) is empty. "
            f"Check band_low, band_high, and frame_size settings."
        )

    eligible_indices = list(range(band_low, band_high))
    n_eligible = len(eligible_indices)

    if n_eligible < 2:
        raise KeySequenceError(
            f"Need at least 2 eligible indices, got {n_eligible}. "
            f"Widen the coefficient band."
        )

    # Maximum distinct (i, j) pairs with i != j from the eligible set:
    max_pairs = n_eligible * (n_eligible - 1) // 2
    if n_bits > max_pairs:
        raise KeySequenceError(
            f"Cannot generate {n_bits} unique pairs from {n_eligible} eligible "
            f"indices (max = {max_pairs}). Reduce payload_bits or widen the band."
        )

    # --- Seed PRNG ---
    seed = _key_to_seed(key)
    rng = np.random.default_rng(seed)

    pairs: List[Tuple[int, int]] = []
    used: set = set()

    # Generate pairs by shuffling the pool and drawing without replacement
    # Use rejection sampling with a capped retry limit
    max_attempts = n_bits * 100
    attempts = 0

    while len(pairs) < n_bits:
        if attempts >= max_attempts:
            raise KeySequenceError(
                f"Could not generate {n_bits} unique pairs after {max_attempts} attempts. "
                "Widen the coefficient band."
            )
        attempts += 1

        # Draw two distinct indices from the eligible pool
        i_idx, j_idx = rng.choice(n_eligible, size=2, replace=False)
        i = eligible_indices[i_idx]
        j = eligible_indices[j_idx]

        # Canonical form: smaller index first to treat (i,j) == (j,i)
        canonical = (min(i, j), max(i, j))
        if canonical not in used:
            used.add(canonical)
            pairs.append((i, j))   # Keep original order (i is "dominant" for bit=1)

    return pairs
