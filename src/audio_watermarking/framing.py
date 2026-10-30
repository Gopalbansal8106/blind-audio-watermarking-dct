"""
framing.py — Frame splitting, zero-padding, and reconstruction.

Design decisions:
  - Frames are non-overlapping (no overlap in Phase 1).
  - The final frame is zero-padded to frame_size if needed.
  - Original sample count is tracked so reconstruction trims correctly.
  - All frames returned as float64 arrays of exactly frame_size samples.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def split_frames(
    samples: np.ndarray,
    frame_size: int,
) -> Tuple[List[np.ndarray], int]:
    """
    Split 1-D audio samples into non-overlapping frames of fixed size.

    Parameters
    ----------
    samples : np.ndarray, dtype=float64, shape=(N,)
        Input audio samples.
    frame_size : int
        Number of samples per frame. Must be > 0.

    Returns
    -------
    frames : list of np.ndarray, each shape=(frame_size,), dtype=float64
        List of frames. The last frame is zero-padded if necessary.
    original_length : int
        The original number of samples (needed for reconstruction).
    """
    if frame_size <= 0:
        raise ValueError(f"frame_size must be positive, got {frame_size}.")
    if samples.ndim != 1:
        raise ValueError(f"Expected 1-D samples array, got shape {samples.shape}.")

    original_length = len(samples)
    # Pad to a multiple of frame_size
    remainder = original_length % frame_size
    if remainder != 0:
        pad_len = frame_size - remainder
        samples = np.concatenate([samples, np.zeros(pad_len, dtype=np.float64)])

    frames = [
        samples[i : i + frame_size].copy().astype(np.float64)
        for i in range(0, len(samples), frame_size)
    ]
    return frames, original_length


def reconstruct(
    frames: List[np.ndarray],
    original_length: int,
) -> np.ndarray:
    """
    Concatenate frames and trim to the original sample count.

    Parameters
    ----------
    frames : list of np.ndarray
        Frames as returned (or processed from) split_frames.
    original_length : int
        Number of samples in the original audio signal.

    Returns
    -------
    samples : np.ndarray, dtype=float64, shape=(original_length,)
    """
    if not frames:
        raise ValueError("frames list is empty.")

    concatenated = np.concatenate(frames)
    return concatenated[:original_length].astype(np.float64)
