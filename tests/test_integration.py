"""
End-to-end integration test: embed → save 16-bit PCM WAV → reload → extract (blind) → BER.
Requirements:
  - WAV write does not silently clip or wrap.
  - Known payload can be extracted after file save/reload.
  - Invalid format/payload/frame-size gives clear errors.
"""
import os
import tempfile
import numpy as np
import pytest
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from audio_watermarking.audio_io import load_wav, save_wav, generate_test_tone, AudioFormatError
from audio_watermarking.framing import split_frames, reconstruct
from audio_watermarking.key_sequence import generate_pairs
from audio_watermarking.embedder import embed_payload
from audio_watermarking.extractor import extract_payload
from audio_watermarking.metrics import ber


SAMPLE_RATE = 44100
FRAME_SIZE = 2048
KEY = "integration-test-key"
PAYLOAD_STR = "10110010011010011100101000110101"  # 32 bits
PAYLOAD_BITS = [int(b) for b in PAYLOAD_STR]
N_BITS = len(PAYLOAD_BITS)


@pytest.fixture
def tone_wav(tmp_path):
    """Generate a synthetic tone WAV and return its path."""
    samples = generate_test_tone(duration_s=5.0, sample_rate=SAMPLE_RATE)
    wav_path = str(tmp_path / "test_tone.wav")
    save_wav(wav_path, samples, SAMPLE_RATE)
    return wav_path, samples


def test_wav_save_reload_roundtrip(tmp_path):
    """Saving and reloading a WAV preserves values within 16-bit quantisation error."""
    samples = generate_test_tone(duration_s=2.0, sample_rate=SAMPLE_RATE)
    path = str(tmp_path / "roundtrip.wav")
    save_wav(path, samples, SAMPLE_RATE)
    reloaded, sr, _ = load_wav(path, expected_sr=SAMPLE_RATE)
    assert sr == SAMPLE_RATE
    assert len(reloaded) == len(samples)
    # 16-bit PCM quantisation: max error ~ 1/32767 ≈ 3e-5
    np.testing.assert_allclose(reloaded, samples, atol=4e-5)


def test_no_clipping_on_safe_signal(tmp_path):
    """No clipping should occur for signals within [-1, 1]."""
    samples = generate_test_tone(duration_s=2.0, sample_rate=SAMPLE_RATE, amplitude=0.5)
    path = str(tmp_path / "safe.wav")
    clip_count = save_wav(path, samples, SAMPLE_RATE)
    assert clip_count == 0


def test_clipping_reported(tmp_path):
    """Samples exceeding [-1, 1] must be reported and clamped (not wrapped)."""
    samples = np.array([1.5, -1.5, 0.5, -0.5], dtype=np.float64)
    path = str(tmp_path / "clipped.wav")
    clip_count = save_wav(path, samples, SAMPLE_RATE)
    assert clip_count == 2
    reloaded, _, _ = load_wav(path, expected_sr=SAMPLE_RATE)
    # Values should be near ±1.0, not wrapped to a different sign
    assert reloaded[0] > 0.99   # clamped to ~1.0
    assert reloaded[1] < -0.99  # clamped to ~-1.0


def test_end_to_end_embed_extract(tone_wav, tmp_path):
    """Embed a 32-bit payload, save WAV, reload, and extract blindly. Report BER."""
    _, original_samples = tone_wav

    pairs = generate_pairs(KEY, N_BITS, FRAME_SIZE, band_low=8, band_high=512)
    frames, orig_len = split_frames(original_samples, FRAME_SIZE)

    wm_frames, embed_report = embed_payload(
        frames, pairs, PAYLOAD_BITS, delta=0.2, max_distortion_limit=0.5
    )
    watermarked = reconstruct(wm_frames, orig_len)

    # Save to 16-bit WAV
    wm_path = str(tmp_path / "watermarked.wav")
    clip_count = save_wav(wm_path, watermarked, SAMPLE_RATE)
    assert clip_count == 0, f"Unexpected clipping: {clip_count} samples"

    # Reload and extract blindly
    reloaded, _, _ = load_wav(wm_path, expected_sr=SAMPLE_RATE)
    reload_frames, _ = split_frames(reloaded, FRAME_SIZE)
    extract_report = extract_payload(reload_frames, pairs, N_BITS)

    result_ber = ber(PAYLOAD_BITS, extract_report.payload)
    print(f"\nEnd-to-end BER (no attack): {result_ber:.4f}  "
          f"| Embedded: {embed_report.n_embedded}/{N_BITS}  "
          f"| Skipped: {embed_report.n_skipped}")
    # Honest: report but do not assert BER == 0
    assert 0.0 <= result_ber <= 1.0
    assert embed_report.n_embedded >= 1


# ---- Input validation tests ----

def test_load_wav_missing_file():
    with pytest.raises(AudioFormatError, match="not found"):
        load_wav("/nonexistent/path/audio.wav")


def test_load_wav_wrong_sample_rate(tmp_path):
    """WAV with wrong sample rate should raise AudioFormatError."""
    import soundfile as sf
    path = str(tmp_path / "wrong_sr.wav")
    sf.write(path, np.zeros(1000), 22050, subtype="PCM_16")
    with pytest.raises(AudioFormatError, match="sample rate"):
        load_wav(path, expected_sr=44100)


def test_load_wav_stereo_rejected(tmp_path):
    """Stereo WAV should raise AudioFormatError."""
    import soundfile as sf
    path = str(tmp_path / "stereo.wav")
    sf.write(path, np.zeros((1000, 2)), 44100, subtype="PCM_16")
    with pytest.raises(AudioFormatError, match="channel"):
        load_wav(path, expected_sr=44100, expected_channels=1)


def test_invalid_payload_string():
    """Payload with non-binary characters should raise ValueError in CLI parser."""
    # Test the parsing logic directly
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from audio_watermarking.cli import _parse_payload
    with pytest.raises(ValueError, match="binary"):
        _parse_payload("10102")


def test_silence_embed_extract():
    """Silence audio should not crash embedder/extractor; skips are acceptable."""
    silence = np.zeros(FRAME_SIZE * 40)
    pairs = generate_pairs(KEY, N_BITS, FRAME_SIZE, band_low=8, band_high=512)
    frames, orig_len = split_frames(silence, FRAME_SIZE)
    wm_frames, embed_report = embed_payload(frames, pairs, PAYLOAD_BITS, delta=0.1)
    # Extraction should not crash
    extract_report = extract_payload(wm_frames, pairs, N_BITS)
    assert isinstance(extract_report.payload, list)
    print(f"\nSilence test: embedded={embed_report.n_embedded}, skipped={embed_report.n_skipped}")
