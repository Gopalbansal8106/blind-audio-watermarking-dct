"""
Tests for metrics.py
Requirements:
  - SNR formula documented and handles silence safely.
  - BER on known payloads produces correct values.
  - NC edge cases: perfect match, all wrong, random.
"""
import math
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from audio_watermarking.metrics import snr_db, ber, normalized_correlation


# ---- SNR ----

def test_snr_identical_signals():
    """Identical signals should give inf SNR."""
    x = np.random.default_rng(0).standard_normal(1000)
    assert math.isinf(snr_db(x, x))


def test_snr_zero_noise():
    """Zero noise array should give inf SNR."""
    x = np.ones(1000) * 0.5
    assert math.isinf(snr_db(x, x.copy()))


def test_snr_known_value():
    """Verify SNR formula against a manually computed example."""
    x = np.array([1.0, 1.0, 1.0, 1.0])
    noise = np.array([0.1, 0.1, 0.1, 0.1])
    y = x + noise
    # signal power = 4, noise power = 4 * 0.01 = 0.04
    expected = 10 * math.log10(4.0 / 0.04)  # 20 dB
    result = snr_db(x, y)
    assert abs(result - expected) < 1e-6


def test_snr_silence_returns_nan():
    """Silence input should return NaN with a warning."""
    x = np.zeros(100)
    y = np.ones(100) * 0.001
    with pytest.warns(RuntimeWarning):
        result = snr_db(x, y)
    assert math.isnan(result)


def test_snr_length_mismatch():
    with pytest.raises(ValueError):
        snr_db(np.ones(100), np.ones(200))


# ---- BER ----

def test_ber_perfect():
    assert ber([1, 0, 1, 1], [1, 0, 1, 1]) == 0.0


def test_ber_all_wrong():
    assert ber([1, 0, 1, 0], [0, 1, 0, 1]) == 1.0


def test_ber_half_wrong():
    result = ber([1, 1, 0, 0], [1, 0, 1, 0])
    assert abs(result - 0.5) < 1e-9


def test_ber_single_bit():
    assert ber([1], [0]) == 1.0
    assert ber([0], [0]) == 0.0


def test_ber_length_mismatch():
    with pytest.raises(ValueError):
        ber([1, 0], [1])


def test_ber_empty():
    with pytest.raises(ValueError):
        ber([], [])


# ---- NC ----

def test_nc_perfect_match():
    """Perfect match should give NC = 1.0."""
    bits = [1, 0, 1, 1, 0, 0, 1, 0]
    assert abs(normalized_correlation(bits, bits) - 1.0) < 1e-9


def test_nc_all_flipped():
    """All bits flipped should give NC = -1.0."""
    bits = [1, 0, 1, 0]
    flipped = [1 - b for b in bits]
    assert abs(normalized_correlation(bits, flipped) - (-1.0)) < 1e-9


def test_nc_all_zeros():
    """Uniform payload (all 0s) vs all 0s: NC = 1.0."""
    bits = [0, 0, 0, 0]
    assert abs(normalized_correlation(bits, bits) - 1.0) < 1e-9


def test_nc_range():
    """NC must be in [-1, 1]."""
    rng = np.random.default_rng(5)
    ref = rng.integers(0, 2, size=64).tolist()
    ext = rng.integers(0, 2, size=64).tolist()
    nc = normalized_correlation(ref, ext)
    assert -1.0 <= nc <= 1.0


def test_nc_length_mismatch():
    with pytest.raises(ValueError):
        normalized_correlation([1, 0], [1])
