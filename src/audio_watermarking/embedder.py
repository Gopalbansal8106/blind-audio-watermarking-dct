"""
embedder.py — DCT-domain coefficient-pair watermark embedding.

Algorithm (per bit b for pair (i, j)):
  Let a = C[i], b_val = C[j].
  Work with magnitudes; preserve existing signs.

  Bit = 1: enforce |C[i]| >= |C[j]| + delta * max(|a|, |b_val|, epsilon)
  Bit = 0: enforce |C[j]| >= |C[i]| + delta * max(|a|, |b_val|, epsilon)

  The required modification is split symmetrically between the two
  coefficients to minimise distortion.

  If the modification required exceeds max_distortion_limit (as a fraction
  of each coefficient's magnitude), the embedding is SKIPPED for that frame
  and logged — no silent embedding.

IMPORTANT: This module does NOT accept original audio; it operates on DCT
coefficients only. Callers pass coefficients in and receive modified
coefficients back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


# Small floor to avoid division by zero when both coefficients are near silence
_EPSILON = 1e-8


@dataclass
class EmbedResult:
    """Result of embedding one watermark bit into one DCT frame."""
    bit: int                    # The bit that was requested to embed
    embedded: bool              # True if successfully embedded
    skip_reason: Optional[str]  # Reason for skipping, or None
    distortion: float           # RMS change applied to the two coefficients


@dataclass
class EmbedReport:
    """Aggregate report for embedding a full payload into audio."""
    n_bits: int
    n_embedded: int
    n_skipped: int
    clip_count: int
    frame_results: List[EmbedResult] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        return self.n_embedded / self.n_bits if self.n_bits > 0 else 0.0


def embed_bit_in_frame(
    coeffs: np.ndarray,
    pair: Tuple[int, int],
    bit: int,
    delta: float = 0.1,
    max_distortion_limit: float = 0.5,
) -> Tuple[np.ndarray, EmbedResult]:
    """
    Embed a single watermark bit into a DCT coefficient array.

    Parameters
    ----------
    coeffs : np.ndarray, dtype=float64, shape=(N,)
        DCT-II coefficients for one frame (modified in-place on a copy).
    pair : (int, int)
        Indices (i, j) in the coefficient array.
    bit : int
        0 or 1.
    delta : float
        Embedding strength as a fraction of the larger coefficient magnitude.
        A higher delta means stronger embedding but more distortion.
    max_distortion_limit : float
        Maximum fractional change allowed for either coefficient.
        If the required change exceeds this, the bit is skipped.

    Returns
    -------
    new_coeffs : np.ndarray
        Modified coefficient array (or original if skipped).
    result : EmbedResult
    """
    if bit not in (0, 1):
        raise ValueError(f"bit must be 0 or 1, got {bit!r}.")

    i, j = pair
    coeffs = coeffs.copy()

    a_raw = coeffs[i]   # signed
    b_raw = coeffs[j]   # signed
    a_mag = abs(a_raw)
    b_mag = abs(b_raw)

    if a_mag <= _EPSILON and b_mag <= _EPSILON:
        return coeffs, EmbedResult(
            bit=bit,
            embedded=False,
            skip_reason="Silence/near-zero coefficient pair; skipped.",
            distortion=0.0,
        )

    # Reference magnitude for scaling delta
    ref_mag = max(a_mag, b_mag, _EPSILON)
    required_gap = delta * ref_mag

    # Signs to preserve
    sign_i = np.sign(a_raw) if a_raw != 0 else 1.0
    sign_j = np.sign(b_raw) if b_raw != 0 else 1.0

    if bit == 1:
        # Enforce |C[i]| >= |C[j]| + required_gap
        current_gap = a_mag - b_mag
        if current_gap >= required_gap:
            # Already satisfies the condition — no change needed
            return coeffs, EmbedResult(bit=bit, embedded=True, skip_reason=None, distortion=0.0)
        shortage = required_gap - current_gap
        # Increase a_mag and decrease b_mag symmetrically
        new_a_mag = a_mag + shortage / 2
        new_b_mag = b_mag - shortage / 2
        # b_mag cannot go negative
        if new_b_mag < 0:
            new_a_mag += abs(new_b_mag)
            new_b_mag = 0.0
    else:
        # Enforce |C[j]| >= |C[i]| + required_gap
        current_gap = b_mag - a_mag
        if current_gap >= required_gap:
            return coeffs, EmbedResult(bit=bit, embedded=True, skip_reason=None, distortion=0.0)
        shortage = required_gap - current_gap
        new_b_mag = b_mag + shortage / 2
        new_a_mag = a_mag - shortage / 2
        if new_a_mag < 0:
            new_b_mag += abs(new_a_mag)
            new_a_mag = 0.0

    # Check distortion limit
    if a_mag > _EPSILON:
        frac_a = abs(new_a_mag - a_mag) / a_mag
        if frac_a > max_distortion_limit:
            return coeffs, EmbedResult(
                bit=bit, embedded=False,
                skip_reason=(
                    f"Distortion on C[{i}] ({frac_a:.3f}) exceeds limit "
                    f"({max_distortion_limit})."
                ),
                distortion=0.0,
            )

    if b_mag > _EPSILON:
        frac_b = abs(new_b_mag - b_mag) / b_mag
        if frac_b > max_distortion_limit:
            return coeffs, EmbedResult(
                bit=bit, embedded=False,
                skip_reason=(
                    f"Distortion on C[{j}] ({frac_b:.3f}) exceeds limit "
                    f"({max_distortion_limit})."
                ),
                distortion=0.0,
            )

    # Apply changes, restoring original signs
    distortion = np.sqrt(((new_a_mag - a_mag) ** 2 + (new_b_mag - b_mag) ** 2) / 2)
    coeffs[i] = sign_i * new_a_mag
    coeffs[j] = sign_j * new_b_mag

    return coeffs, EmbedResult(bit=bit, embedded=True, skip_reason=None, distortion=distortion)


def embed_payload(
    frames: list,
    pairs: list,
    payload_bits: list,
    delta: float = 0.1,
    max_distortion_limit: float = 0.5,
    dct_fn=None,
    idct_fn=None,
) -> Tuple[list, EmbedReport]:
    """
    Embed a full binary payload into a list of audio frames.

    Uses one bit per frame (sequential mapping). Frames beyond the payload
    length are left unmodified.

    Parameters
    ----------
    frames : list of np.ndarray
        Time-domain audio frames from framing.split_frames().
    pairs : list of (int, int)
        Coefficient pairs, one per payload bit.
    payload_bits : list of int (0 or 1)
        Binary payload to embed.
    delta : float
        Embedding strength.
    max_distortion_limit : float
        Max fractional distortion per coefficient.
    dct_fn : callable, optional
        DCT function. Defaults to transforms.dct2.
    idct_fn : callable, optional
        IDCT function. Defaults to transforms.idct2.

    Returns
    -------
    watermarked_frames : list of np.ndarray
        Modified audio frames (time domain).
    report : EmbedReport
    """
    from .transforms import dct2, idct2  # late import to avoid circular deps

    if dct_fn is None:
        dct_fn = dct2
    if idct_fn is None:
        idct_fn = idct2

    n_bits = len(payload_bits)
    if len(pairs) != n_bits:
        raise ValueError(
            f"len(pairs)={len(pairs)} must equal len(payload_bits)={n_bits}."
        )
    if n_bits > len(frames):
        raise ValueError(
            f"Payload has {n_bits} bits but audio only has {len(frames)} frames. "
            "Use a longer audio clip or reduce payload length."
        )

    watermarked = []
    frame_results: List[EmbedResult] = []
    n_embedded = 0
    n_skipped = 0

    for idx, frame in enumerate(frames):
        if idx < n_bits:
            coeffs = dct_fn(frame)
            new_coeffs, result = embed_bit_in_frame(
                coeffs, pairs[idx], payload_bits[idx], delta, max_distortion_limit
            )
            frame_results.append(result)
            if result.embedded:
                n_embedded += 1
                watermarked.append(idct_fn(new_coeffs))
            else:
                n_skipped += 1
                watermarked.append(frame.copy())  # unmodified — skip, not silent embed
        else:
            watermarked.append(frame.copy())

    report = EmbedReport(
        n_bits=n_bits,
        n_embedded=n_embedded,
        n_skipped=n_skipped,
        clip_count=0,  # clip count tracked by audio_io.save_wav
        frame_results=frame_results,
    )
    return watermarked, report


def repeat_payload(payload_bits: List[int], repetitions: int = 1) -> List[int]:
    """Repeat a binary payload ``repetitions`` times for majority-vote redundancy."""
    if repetitions < 1:
        raise ValueError(f"repetitions must be >= 1, got {repetitions}.")
    return list(payload_bits) * repetitions
