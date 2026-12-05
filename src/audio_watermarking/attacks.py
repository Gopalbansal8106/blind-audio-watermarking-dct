"""
attacks.py — Robustness test attacks on watermarked audio.

Attacks:
  1. AWGN       — Additive White Gaussian Noise at specified SNR.
  2. Gain change — Amplitude scaling (amplify / attenuate).
  3. Resampling  — Downsample then upsample back to original rate.
  4. MP3 compress— Encode/decode via FFmpeg subprocess (skipped if unavailable).

All functions:
  - Accept and return float64 numpy arrays normalised to [-1.0, 1.0].
  - Report clipping where applicable.
  - Use fixed random seeds for reproducibility.
  - Never modify the input array (return a new array).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import warnings
from typing import Optional, Tuple

import numpy as np


def awgn(
    samples: np.ndarray,
    target_snr_db: float,
    seed: int = 42,
) -> np.ndarray:
    """
    Add Additive White Gaussian Noise to achieve a target SNR.

    Parameters
    ----------
    samples : np.ndarray, dtype=float64
        Input audio samples.
    target_snr_db : float
        Desired SNR in dB. Lower = more noise.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    noisy : np.ndarray, dtype=float64
        Samples with noise added. May exceed [-1,1]; caller should clamp.
    """
    rng = np.random.default_rng(seed)
    signal_power = np.mean(samples ** 2)

    if signal_power == 0.0:
        warnings.warn(
            "AWGN: input is silence (zero power). Noise will dominate.",
            RuntimeWarning, stacklevel=2
        )
        signal_power = 1e-10  # prevent div-by-zero

    snr_linear = 10 ** (target_snr_db / 10.0)
    noise_power = signal_power / snr_linear
    noise_std = np.sqrt(noise_power)
    noise = rng.normal(0.0, noise_std, size=samples.shape)

    return (samples + noise).astype(np.float64)


def gain_change(
    samples: np.ndarray,
    gain_db: float,
) -> Tuple[np.ndarray, int]:
    """
    Apply a gain change (amplification or attenuation).

    Parameters
    ----------
    samples : np.ndarray, dtype=float64
    gain_db : float
        Gain in dB. Positive = amplify, negative = attenuate.

    Returns
    -------
    (gained, clip_count) : (np.ndarray, int)
        gained    — samples after gain application, clamped to [-1.0, 1.0].
        clip_count— number of samples that were clipped.
    """
    gain_linear = 10 ** (gain_db / 20.0)
    gained = samples * gain_linear
    clip_count = int(np.sum(np.abs(gained) > 1.0))
    if clip_count > 0:
        print(
            f"[gain_change] {clip_count} sample(s) clipped at gain {gain_db:+.1f} dB."
        )
    return np.clip(gained, -1.0, 1.0).astype(np.float64), clip_count


def resample_roundtrip(
    samples: np.ndarray,
    original_sr: int,
    target_sr: int,
) -> np.ndarray:
    """
    Resample to target_sr and back to original_sr (round-trip attack).

    Uses scipy.signal.resample_poly for anti-aliasing.
    The final length is trimmed/padded to match the original sample count.

    Parameters
    ----------
    samples : np.ndarray, dtype=float64
    original_sr : int
        Original sample rate.
    target_sr : int
        Intermediate sample rate for the attack.

    Returns
    -------
    resampled : np.ndarray, dtype=float64, same length as input.
    """
    from scipy.signal import resample_poly
    from math import gcd

    original_len = len(samples)

    # Downsample: original_sr -> target_sr
    down_g = gcd(original_sr, target_sr)
    up1 = target_sr // down_g
    down1 = original_sr // down_g
    downsampled = resample_poly(samples, up1, down1)

    # Upsample: target_sr -> original_sr
    up2 = original_sr // down_g
    down2 = target_sr // down_g
    restored = resample_poly(downsampled, up2, down2)

    # Match original length
    if len(restored) > original_len:
        restored = restored[:original_len]
    elif len(restored) < original_len:
        restored = np.concatenate([
            restored,
            np.zeros(original_len - len(restored), dtype=np.float64)
        ])

    return restored.astype(np.float64)


def mp3_compress(
    samples: np.ndarray,
    sample_rate: int,
    bitrate_kbps: int = 128,
    ffmpeg_path: Optional[str] = None,
) -> Tuple[Optional[np.ndarray], str]:
    """
    Encode audio as MP3 and decode back to PCM (round-trip attack).

    Requires FFmpeg to be available in PATH or at the specified path.
    Returns (None, 'SKIPPED: <reason>') if FFmpeg is unavailable.

    Parameters
    ----------
    samples : np.ndarray, dtype=float64
    sample_rate : int
    bitrate_kbps : int
        MP3 bitrate in kbps (e.g., 64, 128, 192).
    ffmpeg_path : str, optional
        Explicit path to ffmpeg binary.

    Returns
    -------
    (result_samples, status_message) : (np.ndarray | None, str)
        status_message is 'OK' or 'SKIPPED: <reason>'.
    """
    import soundfile as sf

    if ffmpeg_path is None:
        ffmpeg_path = shutil.which("ffmpeg")
    elif not os.path.isfile(ffmpeg_path):
        ffmpeg_path = shutil.which(ffmpeg_path)

    if not ffmpeg_path:
        return None, "SKIPPED: FFmpeg not found in PATH. Install FFmpeg to run MP3 attack."

    with tempfile.TemporaryDirectory() as tmp:
        wav_in = os.path.join(tmp, "input.wav")
        mp3_file = os.path.join(tmp, "compressed.mp3")
        wav_out = os.path.join(tmp, "output.wav")

        # Write input WAV (16-bit PCM)
        clamped = np.clip(samples, -1.0, 1.0)
        sf.write(wav_in, clamped, sample_rate, subtype="PCM_16")

        # Encode to MP3
        encode_cmd = [
            ffmpeg_path, "-y", "-i", wav_in,
            "-b:a", f"{bitrate_kbps}k",
            mp3_file,
        ]
        try:
            subprocess.run(
                encode_cmd, check=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, OSError) as e:
            return None, f"SKIPPED: FFmpeg MP3 encode failed: {e}"

        # Decode back to WAV
        decode_cmd = [
            ffmpeg_path, "-y", "-i", mp3_file,
            "-ar", str(sample_rate),
            "-ac", "1",
            wav_out,
        ]
        try:
            subprocess.run(
                decode_cmd, check=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError as e:
            return None, f"SKIPPED: FFmpeg MP3 decode failed: {e}"

        # Read result
        result, _ = sf.read(wav_out, dtype="float64", always_2d=False)

    # Match original length
    original_len = len(samples)
    if len(result) > original_len:
        result = result[:original_len]
    elif len(result) < original_len:
        result = np.concatenate([
            result,
            np.zeros(original_len - len(result), dtype=np.float64)
        ])

    return result.astype(np.float64), "OK"
