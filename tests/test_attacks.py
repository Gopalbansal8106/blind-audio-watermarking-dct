"""
Tests for attacks.py — AWGN, gain changes, resampling round-trip, and MP3 skip behavior.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from audio_watermarking.attacks import awgn, gain_change, mp3_compress, resample_roundtrip
from audio_watermarking.metrics import snr_db


def _make_broadband(duration_s=1.0, sr=44100, seed=7):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(duration_s * sr)) * 0.2).astype(np.float64)


def test_awgn_target_snr_and_determinism():
    sig = _make_broadband()
    noisy1 = awgn(sig, target_snr_db=30.0, seed=42)
    noisy2 = awgn(sig, target_snr_db=30.0, seed=42)
    np.testing.assert_array_equal(noisy1, noisy2)
    measured = snr_db(sig, noisy1)
    assert abs(measured - 30.0) < 0.5


def test_awgn_does_not_mutate_input():
    sig = _make_broadband()
    copy = sig.copy()
    _ = awgn(sig, target_snr_db=20.0)
    np.testing.assert_array_equal(sig, copy)


def test_awgn_silence_warns():
    silence = np.zeros(4410, dtype=np.float64)
    with pytest.warns(RuntimeWarning, match="silence"):
        out = awgn(silence, target_snr_db=30.0)
    assert len(out) == len(silence)


def test_gain_change_attenuation_and_amplification():
    sig = _make_broadband() * 0.2
    att, clips_att = gain_change(sig, -6.0)
    assert clips_att == 0
    assert np.max(np.abs(att)) < np.max(np.abs(sig))

    amp, clips_amp = gain_change(sig, +3.0)
    assert clips_amp == 0
    assert np.max(np.abs(amp)) > np.max(np.abs(sig))


def test_gain_change_reports_clipping():
    sig = np.array([0.8, -0.8, 0.1], dtype=np.float64)
    gained, clips = gain_change(sig, +6.0)  # ~2x -> +/-1.6
    assert clips == 2
    assert np.max(gained) <= 1.0
    assert np.min(gained) >= -1.0


@pytest.mark.parametrize("target_sr", [22050, 48000])
def test_resample_roundtrip_preserves_length(target_sr):
    sig = _make_broadband(duration_s=1.0, sr=44100)
    out = resample_roundtrip(sig, original_sr=44100, target_sr=target_sr)
    assert len(out) == len(sig)
    assert out.dtype == np.float64


def test_mp3_compress_handles_missing_ffmpeg():
    sig = _make_broadband(duration_s=0.5)
    res, status = mp3_compress(sig, sample_rate=44100, ffmpeg_path="/nonexistent/ffmpeg")
    assert res is None
    assert status.startswith("SKIPPED:")
