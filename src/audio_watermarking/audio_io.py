"""
audio_io.py — WAV reading, writing, and format validation.

Rules:
  - load_wav returns float64 samples normalised to [-1.0, 1.0].
  - save_wav quantises float64 samples to 16-bit PCM safely; reports clipping.
  - All validation errors raise AudioFormatError with a descriptive message.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import soundfile as sf


class AudioFormatError(ValueError):
    """Raised when an audio file does not meet format requirements."""


@dataclass
class AudioMetadata:
    path: str
    sample_rate: int
    channels: int
    frames: int          # original sample count
    subtype: str         # e.g. 'PCM_16'
    duration_s: float


def load_wav(
    path: str,
    expected_sr: int = 44100,
    expected_channels: int = 1,
) -> Tuple[np.ndarray, int, AudioMetadata]:
    """
    Load a WAV file and return (samples_float64, sample_rate, metadata).

    Parameters
    ----------
    path : str
        Path to the WAV file.
    expected_sr : int
        Required sample rate. Raises AudioFormatError if mismatch.
    expected_channels : int
        Required channel count (1 = mono). Raises AudioFormatError if mismatch.

    Returns
    -------
    samples : np.ndarray, dtype=float64, shape=(N,)
        Audio samples normalised to [-1.0, 1.0].
    sample_rate : int
    metadata : AudioMetadata
    """
    if not os.path.isfile(path):
        raise AudioFormatError(f"File not found: {path!r}")

    info = sf.info(path)

    if info.samplerate != expected_sr:
        raise AudioFormatError(
            f"Expected sample rate {expected_sr} Hz, got {info.samplerate} Hz in {path!r}."
        )

    if info.channels != expected_channels:
        raise AudioFormatError(
            f"Expected {expected_channels} channel(s), got {info.channels} in {path!r}. "
            "Convert to mono before processing."
        )

    if info.format != "WAV":
        raise AudioFormatError(
            f"Expected WAV format, got {info.format!r} in {path!r}."
        )

    samples, sr = sf.read(path, dtype="float64", always_2d=False)

    if samples.ndim != 1:
        # Should not happen if channels==1, but guard anyway
        raise AudioFormatError(
            f"Loaded samples have unexpected shape {samples.shape}."
        )

    meta = AudioMetadata(
        path=path,
        sample_rate=sr,
        channels=info.channels,
        frames=info.frames,
        subtype=info.subtype,
        duration_s=info.frames / sr,
    )

    return samples, sr, meta


def save_wav(
    path: str,
    samples: np.ndarray,
    sample_rate: int = 44100,
) -> int:
    """
    Save float64 samples as a 16-bit PCM WAV file.

    Clamps values that exceed [-1.0, 1.0] to prevent integer wraparound.
    Reports the number of clipped samples (does NOT silently ignore them).

    Parameters
    ----------
    path : str
        Output file path. Parent directories are created if needed.
    samples : np.ndarray, dtype=float64
        Audio samples in [-1.0, 1.0].
    sample_rate : int

    Returns
    -------
    clip_count : int
        Number of samples that were clipped. 0 means no clipping.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    clip_count = int(np.sum(np.abs(samples) > 1.0))
    if clip_count > 0:
        print(
            f"[save_wav] WARNING: {clip_count} sample(s) clipped when saving to {path!r}. "
            "Clamping to [-1.0, 1.0]."
        )

    clamped = np.clip(samples, -1.0, 1.0)
    sf.write(path, clamped, sample_rate, subtype="PCM_16")

    return clip_count


def generate_test_tone(
    duration_s: float = 5.0,
    sample_rate: int = 44100,
    frequencies: tuple = (440, 880, 1760),
    amplitude: float = 0.5,
) -> np.ndarray:
    """
    Generate a composite sine-wave test tone (float64, normalised).

    Parameters
    ----------
    duration_s : float
        Duration in seconds.
    sample_rate : int
    frequencies : tuple of float
        Frequencies (Hz) to mix together with equal weight.
    amplitude : float
        Peak amplitude for each component (sum may exceed 1.0 if not careful;
        the final mix is normalised to the given amplitude).

    Returns
    -------
    samples : np.ndarray, dtype=float64, shape=(N,)
    """
    t = np.linspace(0, duration_s, int(duration_s * sample_rate), endpoint=False)
    wave = sum(np.sin(2 * np.pi * f * t) for f in frequencies)
    # Normalise to requested amplitude
    peak = np.max(np.abs(wave))
    if peak > 0:
        wave = wave / peak * amplitude
    return wave.astype(np.float64)
