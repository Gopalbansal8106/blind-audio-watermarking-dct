"""
Tests for wrong-key behavior, erasures in BER, silence skip, CLI workflow, and experiments.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from audio_watermarking.audio_io import load_wav, save_wav
from audio_watermarking.cli import main as cli_main
from audio_watermarking.embedder import embed_bit_in_frame, embed_payload
from audio_watermarking.experiments import _run_single
from audio_watermarking.extractor import extract_payload
from audio_watermarking.framing import reconstruct, split_frames
from audio_watermarking.key_sequence import generate_pairs
from audio_watermarking.metrics import ber
from audio_watermarking.transforms import dct2


def _make_broadband_audio(n_frames=40, frame_size=2048, seed=123):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n_frames * frame_size) * 0.15).astype(np.float64)


def test_wrong_key_extraction_fails():
    """Requirement: test wrong-key behavior instead of assuming it."""
    samples = _make_broadband_audio()
    frame_size = 2048
    payload = [int(b) for b in "10110010011010011100101000110101"]
    right_key = "correct-owner-key-2026"
    wrong_key = "attacker-wrong-key-9999"

    frames, orig_len = split_frames(samples, frame_size)
    right_pairs = generate_pairs(right_key, len(payload), frame_size, 8, 512)
    wrong_pairs = generate_pairs(wrong_key, len(payload), frame_size, 8, 512)

    wm_frames, _ = embed_payload(
        frames, right_pairs, payload, delta=0.15, max_distortion_limit=50.0
    )
    wm_audio = reconstruct(wm_frames, orig_len)
    reload_frames, _ = split_frames(wm_audio, frame_size)

    right_report = extract_payload(reload_frames, right_pairs, len(payload))
    wrong_report = extract_payload(reload_frames, wrong_pairs, len(payload))

    right_ber = ber(payload, right_report.payload)
    wrong_ber = ber(payload, wrong_report.payload)

    assert right_ber == 0.0
    assert wrong_ber > 0.2, f"Expected wrong key to fail, got BER={wrong_ber}"


def test_silence_pair_is_skipped_in_embedder():
    """True silence coefficients must return embedded=False rather than silent success."""
    coeffs = dct2(np.zeros(2048, dtype=np.float64))
    _, res = embed_bit_in_frame(coeffs, (50, 100), bit=1, delta=0.1, max_distortion_limit=50.0)
    assert not res.embedded
    assert res.skip_reason is not None


def test_erasure_threshold_counts_as_error_in_ber():
    """Low-confidence bits below confidence_threshold are marked erased and counted in BER."""
    samples = _make_broadband_audio(n_frames=10)
    frames, _ = split_frames(samples, 2048)
    pairs = generate_pairs("erasure-key", 8, 2048, 8, 512)
    payload = [0, 1, 0, 1, 0, 1, 0, 1]

    # Embed with tiny delta so confidence margins stay small
    wm_frames, _ = embed_payload(frames, pairs, payload, delta=0.01, max_distortion_limit=50.0)
    # Huge confidence threshold forces all 8 bits into erasure
    report = extract_payload(wm_frames, pairs, 8, confidence_threshold=1000.0)
    assert report.n_erasures == 8

    erasure_mask = [br.is_erasure for br in report.bit_results]
    assert ber(payload, report.payload, erasure_mask=erasure_mask) == 1.0


def test_cli_embed_extract_evaluate_roundtrip(tmp_path, monkeypatch, capsys):
    """Test CLI embed -> extract -> evaluate end-to-end."""
    samples = _make_broadband_audio()
    in_wav = str(tmp_path / "input.wav")
    wm_wav = str(tmp_path / "watermarked.wav")
    out_txt = str(tmp_path / "extracted.txt")
    payload_str = "10110010011010011100101000110101"

    save_wav(in_wav, samples, 44100)
    monkeypatch.setenv("WATERMARK_TEST_KEY", "cli-test-secret-2026")

    monkeypatch.setattr(
        sys, "argv",
        [
            "audio_watermarking", "--config", "nonexistent.yaml",
            "embed", "--input", in_wav, "--output", wm_wav,
            "--payload", payload_str, "--key-env", "WATERMARK_TEST_KEY",
            "--delta", "0.15",
        ],
    )
    cli_main()
    assert os.path.isfile(wm_wav)

    monkeypatch.setattr(
        sys, "argv",
        [
            "audio_watermarking", "--config", "nonexistent.yaml",
            "extract", "--input", wm_wav, "--output", out_txt,
            "--key-env", "WATERMARK_TEST_KEY",
        ],
    )
    cli_main()
    with open(out_txt, "r") as f:
        extracted = f.read().strip()
    assert extracted == payload_str

    monkeypatch.setattr(
        sys, "argv",
        [
            "audio_watermarking", "--config", "nonexistent.yaml",
            "evaluate", "--original", in_wav, "--watermarked", wm_wav,
            "--payload", payload_str, "--key-env", "WATERMARK_TEST_KEY",
        ],
    )
    cli_main()
    captured = capsys.readouterr().out
    assert "BER : 0.0000" in captured


def test_experiment_single_reports_attacked_snr(tmp_path):
    """Attacked experiment rows must report post-attack SNR as snr_db and pre-attack as snr_watermarked_db."""
    from audio_watermarking.attacks import awgn

    samples = _make_broadband_audio()
    payload = [int(b) for b in "10110010011010011100101000110101"]
    row = _run_single(
        original=samples,
        sample_rate=44100,
        payload_bits=payload,
        key="exp-key",
        frame_size=2048,
        delta=0.1,
        band_low=8,
        band_high=512,
        max_distortion_limit=50.0,
        confidence_threshold=0.0,
        attack_name="awgn_20dB",
        attack_fn=lambda s: awgn(s, 20.0, seed=42),
        output_dir=str(tmp_path),
    )
    assert row is not None
    assert row["snr_watermarked_db"] > 35.0
    assert 18.0 < row["snr_db"] < 22.0
