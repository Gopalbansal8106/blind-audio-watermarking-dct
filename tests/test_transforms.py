"""
Tests for transforms.py
Requirement: DCT then IDCT reconstructs a frame within numerical tolerance.
"""
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from audio_watermarking.transforms import dct2, idct2


def test_dct_idct_roundtrip_sine():
    """IDCT(DCT(x)) should equal x to within 1e-10."""
    rng = np.random.default_rng(0)
    frame = rng.standard_normal(2048)
    reconstructed = idct2(dct2(frame))
    np.testing.assert_allclose(reconstructed, frame, atol=1e-10)


def test_dct_idct_roundtrip_zeros():
    """Round-trip of a zero frame should remain zero."""
    frame = np.zeros(2048)
    reconstructed = idct2(dct2(frame))
    np.testing.assert_allclose(reconstructed, frame, atol=1e-12)


@pytest.mark.parametrize("frame_size", [512, 1024, 2048, 4096])
def test_dct_idct_roundtrip_sizes(frame_size):
    """Round-trip holds across all supported frame sizes."""
    rng = np.random.default_rng(frame_size)
    frame = rng.standard_normal(frame_size)
    reconstructed = idct2(dct2(frame))
    np.testing.assert_allclose(reconstructed, frame, atol=1e-10)


def test_dct_output_shape():
    frame = np.ones(1024)
    coeffs = dct2(frame)
    assert coeffs.shape == (1024,)


def test_idct_output_shape():
    coeffs = np.zeros(2048)
    coeffs[1] = 1.0
    frame = idct2(coeffs)
    assert frame.shape == (2048,)


def test_dct_raises_on_2d():
    with pytest.raises(ValueError):
        dct2(np.ones((4, 4)))


def test_idct_raises_on_2d():
    with pytest.raises(ValueError):
        idct2(np.ones((4, 4)))
