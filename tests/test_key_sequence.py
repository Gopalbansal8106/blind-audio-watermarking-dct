"""
Tests for key_sequence.py
Requirements:
  - Same key/config gives exactly the same coefficient-pair sequence.
  - Different keys usually give different sequences.
  - No duplicate pairs. No DC (index 0). All indices in eligible band.
"""
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from audio_watermarking.key_sequence import generate_pairs, KeySequenceError


KEY_A = "test-key-alpha"
KEY_B = "test-key-beta"


def test_same_key_same_sequence():
    """Same key must produce identical pairs."""
    p1 = generate_pairs(KEY_A, n_bits=32, frame_size=2048, band_low=8, band_high=512)
    p2 = generate_pairs(KEY_A, n_bits=32, frame_size=2048, band_low=8, band_high=512)
    assert p1 == p2


def test_different_keys_different_sequences():
    """Different keys should produce different pair sequences."""
    p1 = generate_pairs(KEY_A, n_bits=32, frame_size=2048, band_low=8, band_high=512)
    p2 = generate_pairs(KEY_B, n_bits=32, frame_size=2048, band_low=8, band_high=512)
    assert p1 != p2, "Different keys produced identical sequences (very unlikely if PRNG is correct)."


def test_no_dc_index():
    """Index 0 (DC) must never appear in any pair."""
    pairs = generate_pairs(KEY_A, n_bits=64, frame_size=2048, band_low=1, band_high=256)
    for i, j in pairs:
        assert i != 0, f"DC index 0 found at position i in pair ({i}, {j})"
        assert j != 0, f"DC index 0 found at position j in pair ({i}, {j})"


def test_all_indices_in_band():
    """All indices must be within [band_low, band_high)."""
    band_low, band_high = 10, 300
    pairs = generate_pairs(KEY_A, n_bits=50, frame_size=2048, band_low=band_low, band_high=band_high)
    for i, j in pairs:
        assert band_low <= i < band_high, f"Index {i} out of band [{band_low}, {band_high})"
        assert band_low <= j < band_high, f"Index {j} out of band [{band_low}, {band_high})"


def test_no_duplicate_pairs():
    """No pair (i,j) should appear more than once (canonically)."""
    pairs = generate_pairs(KEY_A, n_bits=100, frame_size=2048, band_low=8, band_high=512)
    canonical = [tuple(sorted(p)) for p in pairs]
    assert len(canonical) == len(set(canonical)), "Duplicate pairs detected."


def test_no_self_pairs():
    """i must not equal j in any pair."""
    pairs = generate_pairs(KEY_A, n_bits=50, frame_size=2048, band_low=8, band_high=512)
    for i, j in pairs:
        assert i != j, f"Self-pair ({i}, {i}) detected."


def test_empty_band_raises():
    """band_low >= band_high should raise KeySequenceError."""
    with pytest.raises(KeySequenceError):
        generate_pairs(KEY_A, n_bits=1, frame_size=2048, band_low=500, band_high=400)


def test_too_many_bits_raises():
    """Requesting more unique pairs than possible should raise."""
    with pytest.raises(KeySequenceError):
        # Band of 3 indices -> max 3 pairs; requesting 10
        generate_pairs(KEY_A, n_bits=10, frame_size=2048, band_low=8, band_high=11)


def test_exact_length():
    """Returns exactly n_bits pairs."""
    for n in [1, 8, 32, 64]:
        pairs = generate_pairs(KEY_A, n_bits=n, frame_size=2048, band_low=8, band_high=512)
        assert len(pairs) == n
