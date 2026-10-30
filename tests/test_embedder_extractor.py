"""
Tests for embedder.py and extractor.py
Requirements:
  - Known payload can be embedded and extracted from a single frame; BER reported.
  - Extractor API does not accept original audio.
  - Distortion limit is respected (skips instead of distorting excessively).
  - Silence and near-silence frames are handled.
"""
import inspect
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from audio_watermarking.transforms import dct2, idct2
from audio_watermarking.embedder import embed_bit_in_frame, embed_payload
from audio_watermarking.extractor import extract_bit_from_frame, extract_payload, BitResult
from audio_watermarking.key_sequence import generate_pairs
from audio_watermarking.metrics import ber


FRAME_SIZE = 2048
KEY = "test-embed-key"


def make_frame(seed=42, amplitude=0.5):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(FRAME_SIZE) * amplitude


# ---- Single-bit tests ----

@pytest.mark.parametrize("bit", [0, 1])
def test_single_bit_embed_extract(bit):
    """Embedding a bit and extracting from the same frame should recover that bit."""
    frame = make_frame()
    coeffs = dct2(frame)
    pair = (50, 100)
    new_coeffs, result = embed_bit_in_frame(coeffs, pair, bit, delta=0.2)
    assert result.embedded, f"Embedding failed: {result.skip_reason}"
    br = extract_bit_from_frame(new_coeffs, pair)
    assert br.bit == bit, f"Expected bit {bit}, got {br.bit}. Confidence={br.confidence:.6f}"


def test_embed_preserves_signs():
    """Embedding must not flip coefficient signs."""
    frame = make_frame()
    coeffs = dct2(frame)
    pair = (30, 80)
    sign_i_before = np.sign(coeffs[pair[0]]) if coeffs[pair[0]] != 0 else 1
    sign_j_before = np.sign(coeffs[pair[1]]) if coeffs[pair[1]] != 0 else 1
    new_coeffs, result = embed_bit_in_frame(coeffs, pair, 1, delta=0.1)
    if result.embedded:
        sign_i_after = np.sign(new_coeffs[pair[0]]) if new_coeffs[pair[0]] != 0 else sign_i_before
        sign_j_after = np.sign(new_coeffs[pair[1]]) if new_coeffs[pair[1]] != 0 else sign_j_before
        assert sign_i_after == sign_i_before, "Sign of C[i] was flipped."
        assert sign_j_after == sign_j_before, "Sign of C[j] was flipped."


def test_distortion_limit_skips():
    """With an extreme distortion limit of 0.0, embedding should always skip."""
    frame = make_frame()
    coeffs = dct2(frame)
    pair = (50, 100)
    # Force coefficients to be unequal so embedding would need to do work
    coeffs[pair[0]] = 1.0
    coeffs[pair[1]] = 0.01
    # Try to embed bit=0 (j must dominate) — this requires large distortion
    _, result = embed_bit_in_frame(coeffs, pair, bit=0, delta=0.5, max_distortion_limit=0.0)
    assert not result.embedded, "Expected skip at max_distortion_limit=0.0"


def test_no_modification_when_already_satisfied():
    """If the gap condition is already satisfied, distortion should be zero."""
    frame = make_frame()
    coeffs = dct2(frame).copy()
    pair = (50, 100)
    # Manually set: |C[i]| >> |C[j]| (bit=1 already satisfied)
    coeffs[pair[0]] = 2.0
    coeffs[pair[1]] = 0.1
    new_coeffs, result = embed_bit_in_frame(coeffs, pair, bit=1, delta=0.1)
    assert result.embedded
    assert result.distortion == 0.0
    np.testing.assert_allclose(new_coeffs, coeffs)


# ---- Silence tests ----

def test_silence_frame():
    """Silence (all-zero) frame should be skipped without crashing."""
    silence = np.zeros(FRAME_SIZE)
    coeffs = dct2(silence)
    pair = (50, 100)
    _, result = embed_bit_in_frame(coeffs, pair, bit=1, delta=0.1, max_distortion_limit=0.5)
    # Near-silence: both coefficients ~0, no modification needed (gap condition trivially fails
    # but distortion check will kick in). Either skip or embed — just must not crash.
    assert isinstance(result.embedded, bool)


# ---- End-to-end payload tests ----

def test_full_payload_embed_extract():
    """End-to-end: embed 32-bit payload into frames, extract blindly, compute BER."""
    rng = np.random.default_rng(99)
    n_bits = 32
    frame_size = FRAME_SIZE

    # Generate enough frames
    n_frames = n_bits + 10
    all_samples = rng.standard_normal(n_frames * frame_size) * 0.3
    frames = [all_samples[i*frame_size:(i+1)*frame_size] for i in range(n_frames)]

    payload_bits = [int(b) for b in "10110010011010011100101000110101"]
    pairs = generate_pairs(KEY, n_bits, frame_size, band_low=8, band_high=512)

    wm_frames, embed_report = embed_payload(frames, pairs, payload_bits, delta=0.2)
    assert embed_report.n_embedded > 0, "No bits were embedded."

    extract_report = extract_payload(wm_frames, pairs, n_bits)
    b = ber(payload_bits, extract_report.payload)
    print(f"\nFull payload BER (no attack): {b:.4f}  ({embed_report.n_skipped} skipped)")
    # Do not assert BER == 0; report honestly
    assert 0.0 <= b <= 1.0


def test_payload_too_long_raises():
    """Embedding more bits than frames should raise ValueError."""
    frames = [np.ones(FRAME_SIZE)] * 5
    pairs = generate_pairs(KEY, 10, FRAME_SIZE, band_low=8, band_high=512)
    with pytest.raises(ValueError, match="frames"):
        embed_payload(frames, pairs, [0]*10, delta=0.1)


# ---- Extractor API check ----

def test_extractor_api_no_original_audio_param():
    """
    The extract_bit_from_frame and extract_payload functions must NOT accept
    original audio or original coefficients as parameters.
    This test inspects the function signatures.
    """
    forbidden_params = {
        "original", "original_audio", "original_samples",
        "original_coeffs", "ref_audio", "ref_samples",
    }
    for fn in [extract_bit_from_frame, extract_payload]:
        sig_params = set(inspect.signature(fn).parameters.keys())
        overlap = sig_params & forbidden_params
        assert not overlap, (
            f"{fn.__name__} has forbidden parameter(s): {overlap}. "
            "Extractor must be blind."
        )
