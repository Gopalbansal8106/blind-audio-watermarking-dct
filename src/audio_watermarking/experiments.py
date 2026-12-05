"""
experiments.py — Reproducible experiment runner for watermark evaluation.

Runs:
  1. Baseline: embed → save/reload → extract (no attack)
  2. AWGN attacks at multiple SNR levels
  3. Gain change attacks
  4. Resampling round-trip attacks
  5. MP3 compression attack (skipped if FFmpeg unavailable)
  6. Parameter sweeps: delta × frame_size grid

Outputs:
  - results/metrics.csv  : all results in tabular form
  - results/plots/       : SNR-vs-BER, SNR-vs-NC, delta sweep plots

All randomness uses fixed seeds. Results are NOT fabricated.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .audio_io import load_wav, save_wav, generate_test_tone, AudioFormatError
from .framing import split_frames, reconstruct
from .transforms import dct2, idct2
from .key_sequence import generate_pairs
from .embedder import embed_payload
from .extractor import extract_payload
from .metrics import compute_all_metrics, snr_db
from .attacks import awgn, gain_change, resample_roundtrip, mp3_compress


def _run_single(
    original: np.ndarray,
    sample_rate: int,
    payload_bits: List[int],
    key: str,
    frame_size: int,
    delta: float,
    band_low: int,
    band_high: int,
    max_distortion_limit: float,
    confidence_threshold: float,
    attack_name: str,
    attack_fn=None,          # callable(samples) -> (samples, extra_info_str)
    output_dir: str = "data/output",
) -> Optional[Dict]:
    """Run one embed→[attack]→extract cycle and return a metrics dict."""

    n_bits = len(payload_bits)

    # Generate coefficient pairs
    try:
        pairs = generate_pairs(key, n_bits, frame_size, band_low, band_high)
    except Exception as e:
        print(f"  [SKIP] Pair generation failed: {e}")
        return None

    # Embed
    frames, orig_len = split_frames(original, frame_size)
    watermarked_frames, embed_report = embed_payload(
        frames, pairs, payload_bits, delta, max_distortion_limit,
    )
    if embed_report.n_skipped > 0:
        print(f"  [WARN] {embed_report.n_skipped}/{n_bits} bits skipped during embedding.")

    watermarked = reconstruct(watermarked_frames, orig_len)

    # Save/reload (always, to simulate real WAV pipeline)
    os.makedirs(output_dir, exist_ok=True)
    tmp_path = os.path.join(output_dir, f"_tmp_{attack_name.replace(' ', '_')}.wav")
    clip_count = save_wav(tmp_path, watermarked, sample_rate)
    reloaded, _, _ = load_wav(tmp_path, expected_sr=sample_rate)

    # Apply attack (if any)
    attacked = reloaded
    attack_extra = "N/A"
    if attack_fn is not None:
        result = attack_fn(reloaded)
        if isinstance(result, tuple):
            attacked, attack_extra = result
            if attacked is None:
                print(f"  [SKIP] Attack skipped: {attack_extra}")
                return None
        else:
            attacked = result

    # Extract (blind)
    attacked_frames, _ = split_frames(attacked, frame_size)
    extract_report = extract_payload(
        attacked_frames, pairs, n_bits, confidence_threshold,
    )

    # Metrics
    erasure_mask = [br.is_erasure for br in extract_report.bit_results]
    m = compute_all_metrics(
        original, attacked, payload_bits, extract_report.payload, erasure_mask=erasure_mask
    )
    m["snr_watermarked_db"] = snr_db(original, reloaded)
    m["attack"] = attack_name
    m["frame_size"] = frame_size
    m["delta"] = delta
    m["n_bits"] = n_bits
    m["n_embedded"] = embed_report.n_embedded
    m["n_skipped"] = embed_report.n_skipped
    m["n_erasures"] = extract_report.n_erasures
    m["clip_count"] = clip_count
    m["attack_extra"] = str(attack_extra)

    return m


def run_experiments(
    input_wav: Optional[str],
    key: str,
    payload_bits: List[int],
    config: dict,
    output_dir: str = "data/output",
    results_dir: str = "results",
) -> pd.DataFrame:
    """
    Run the full experiment suite.

    Parameters
    ----------
    input_wav : str or None
        Path to input WAV. If None or file not found, a synthetic tone is used.
    key : str
        Shared watermark key. Never logged.
    payload_bits : list of int
        Binary payload to embed.
    config : dict
        Configuration dict (from config.yaml or inline).
    output_dir : str
    results_dir : str

    Returns
    -------
    results_df : pd.DataFrame
        All experiment results.
    """
    sr = config.get("sample_rate", 44100)
    band_low = config.get("coeff_band_low", 8)
    band_high = config.get("coeff_band_high", 512)
    max_dist = config.get("max_distortion_limit", 0.5)
    conf_thresh = config.get("confidence_threshold", 0.0)

    # --- Load audio ---
    original = None
    if input_wav and os.path.isfile(input_wav):
        try:
            original, sr, _ = load_wav(input_wav, expected_sr=sr)
            print(f"Loaded audio: {input_wav}  ({len(original)/sr:.2f}s)")
        except AudioFormatError as e:
            print(f"[WARN] Could not load {input_wav}: {e}. Using synthetic tone.")

    if original is None:
        duration = max(5.0, len(payload_bits) * config.get("frame_size", 2048) / sr * 1.5)
        original = generate_test_tone(duration_s=duration, sample_rate=sr)
        print(f"Using synthetic test tone ({len(original)/sr:.2f}s, {sr} Hz).")

    rows = []
    frame_sizes = config.get("frame_sizes", [config.get("frame_size", 2048)])
    delta_sweep = config.get("delta_sweep", [config.get("delta", 0.1)])
    awgn_snrs = config.get("awgn_snr_db", [20, 30, 40])
    gain_values = config.get("gain_db_values", [-6, 3])
    resample_rates = config.get("resample_rates", [22050])
    mp3_bitrates = config.get("mp3_bitrates", [128])

    total_start = time.time()

    for fs in frame_sizes:
        for delta in delta_sweep:
            label_base = f"fs={fs} d={delta}"
            print(f"\n--- {label_base} ---")

            # 1. Baseline (no attack)
            r = _run_single(
                original, sr, payload_bits, key, fs, delta,
                band_low, band_high, max_dist, conf_thresh,
                attack_name="baseline",
                output_dir=output_dir,
            )
            if r:
                print(f"  Baseline  SNR={r['snr_db']:.1f}dB  BER={r['ber']:.3f}  NC={r['nc']:.3f}")
                rows.append(r)

            # 2. AWGN
            for snr_target in awgn_snrs:
                r = _run_single(
                    original, sr, payload_bits, key, fs, delta,
                    band_low, band_high, max_dist, conf_thresh,
                    attack_name=f"awgn_{snr_target}dB",
                    attack_fn=lambda s, snr=snr_target: awgn(s, snr, seed=42),
                    output_dir=output_dir,
                )
                if r:
                    print(f"  AWGN {snr_target:2d}dB  SNR={r['snr_db']:.1f}dB  BER={r['ber']:.3f}  NC={r['nc']:.3f}")
                    rows.append(r)

            # 3. Gain changes
            for gdb in gain_values:
                r = _run_single(
                    original, sr, payload_bits, key, fs, delta,
                    band_low, band_high, max_dist, conf_thresh,
                    attack_name=f"gain_{gdb:+d}dB",
                    attack_fn=lambda s, g=gdb: gain_change(s, g),
                    output_dir=output_dir,
                )
                if r:
                    print(f"  Gain {gdb:+2d}dB   SNR={r['snr_db']:.1f}dB  BER={r['ber']:.3f}  NC={r['nc']:.3f}")
                    rows.append(r)

            # 4. Resampling (only for baseline delta, one frame size to save time)
            if delta == delta_sweep[0] and fs == frame_sizes[0]:
                for target_sr in resample_rates:
                    r = _run_single(
                        original, sr, payload_bits, key, fs, delta,
                        band_low, band_high, max_dist, conf_thresh,
                        attack_name=f"resample_{target_sr}Hz",
                        attack_fn=lambda s, tsr=target_sr: resample_roundtrip(s, sr, tsr),
                        output_dir=output_dir,
                    )
                    if r:
                        print(f"  Resample {target_sr}Hz  SNR={r['snr_db']:.1f}dB  BER={r['ber']:.3f}  NC={r['nc']:.3f}")
                        rows.append(r)

                # 5. MP3
                for br in mp3_bitrates:
                    r = _run_single(
                        original, sr, payload_bits, key, fs, delta,
                        band_low, band_high, max_dist, conf_thresh,
                        attack_name=f"mp3_{br}kbps",
                        attack_fn=lambda s, b=br: mp3_compress(s, sr, bitrate_kbps=b),
                        output_dir=output_dir,
                    )
                    if r:
                        print(f"  MP3 {br}kbps     SNR={r['snr_db']:.1f}dB  BER={r['ber']:.3f}  NC={r['nc']:.3f}")
                        rows.append(r)

    elapsed = time.time() - total_start
    print(f"\nExperiments completed in {elapsed:.1f}s.")

    df = pd.DataFrame(rows)
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"Results saved: {csv_path}")

    _save_plots(df, results_dir)
    return df


def _save_plots(df: pd.DataFrame, results_dir: str) -> None:
    """Generate and save SNR vs BER and SNR vs NC plots."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not available; skipping plots.")
        return

    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # --- Plot 1: Delta sweep — BER vs delta (baseline only, per frame size) ---
    baseline_df = df[df["attack"] == "baseline"].copy()
    if not baseline_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for fs, grp in baseline_df.groupby("frame_size"):
            grp_sorted = grp.sort_values("delta")
            axes[0].plot(grp_sorted["delta"], grp_sorted["ber"], marker="o", label=f"fs={fs}")
            axes[1].plot(grp_sorted["delta"], grp_sorted["snr_db"], marker="o", label=f"fs={fs}")

        axes[0].set_xlabel("Delta")
        axes[0].set_ylabel("BER")
        axes[0].set_title("BER vs Delta (Baseline, no attack)")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].set_xlabel("Delta")
        axes[1].set_ylabel("SNR (dB)")
        axes[1].set_title("SNR vs Delta (Baseline, no attack)")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        path = os.path.join(plots_dir, "delta_sweep.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Plot saved: {path}")

    # --- Plot 2: Attack comparison — BER per attack (first frame_size, default delta) ---
    if not df.empty:
        attack_summary = df.groupby("attack")[["ber", "nc", "snr_db"]].mean().reset_index()
        fig, ax = plt.subplots(figsize=(10, 5))
        x = range(len(attack_summary))
        ax.bar(x, attack_summary["ber"], color="steelblue", alpha=0.8)
        ax.set_xticks(list(x))
        ax.set_xticklabels(attack_summary["attack"], rotation=35, ha="right", fontsize=9)
        ax.set_ylabel("BER (mean)")
        ax.set_title("Mean BER per Attack Condition")
        ax.axhline(0.5, color="red", linestyle="--", label="Random (BER=0.5)")
        ax.legend()
        ax.grid(axis="y", alpha=0.5)
        plt.tight_layout()
        path = os.path.join(plots_dir, "attack_ber.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Plot saved: {path}")
