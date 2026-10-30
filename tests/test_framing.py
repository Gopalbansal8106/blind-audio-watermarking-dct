"""
Tests for framing.py
Requirements:
  - Framing/reconstruction preserves sample count and alignment.
  - Final frame is zero-padded when needed.
"""
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from audio_watermarking.framing import split_frames, reconstruct


def test_roundtrip_exact_multiple():
    """Split and reconstruct with exact multiple of frame_size."""
    samples = np.random.default_rng(1).standard_normal(4096)
    frames, orig_len = split_frames(samples, 1024)
    result = reconstruct(frames, orig_len)
    assert len(result) == len(samples)
    np.testing.assert_allclose(result, samples, atol=1e-14)


def test_roundtrip_with_padding():
    """Split and reconstruct when length is not a multiple of frame_size."""
    samples = np.random.default_rng(2).standard_normal(5000)
    frames, orig_len = split_frames(samples, 2048)
    assert orig_len == 5000
    result = reconstruct(frames, orig_len)
    assert len(result) == 5000
    np.testing.assert_allclose(result, samples, atol=1e-14)


def test_frame_count():
    """Correct number of frames returned."""
    samples = np.ones(7000)
    frames, orig_len = split_frames(samples, 2048)
    # ceil(7000 / 2048) = 4
    assert len(frames) == 4


def test_all_frames_same_size():
    """All frames are exactly frame_size samples."""
    samples = np.ones(5100)
    frames, _ = split_frames(samples, 1024)
    for f in frames:
        assert len(f) == 1024


def test_last_frame_padding():
    """Last frame is zero-padded if audio doesn't fill it."""
    samples = np.ones(2050)  # 2050 samples, frame_size=2048 -> 2 frames, last has 2 real + 2046 zeros
    frames, orig_len = split_frames(samples, 2048)
    assert len(frames) == 2
    # First frame: all ones
    np.testing.assert_allclose(frames[0], np.ones(2048))
    # Second frame: first 2 ones, rest zeros
    expected_last = np.zeros(2048)
    expected_last[:2] = 1.0
    np.testing.assert_allclose(frames[1], expected_last)


def test_original_length_preserved():
    """orig_len returned by split_frames equals input length."""
    for n in [100, 2048, 9999, 44100]:
        samples = np.zeros(n)
        _, orig_len = split_frames(samples, 512)
        assert orig_len == n


def test_invalid_frame_size():
    with pytest.raises(ValueError):
        split_frames(np.ones(100), 0)


def test_invalid_input_dimensions():
    with pytest.raises(ValueError):
        split_frames(np.ones((10, 10)), 5)
