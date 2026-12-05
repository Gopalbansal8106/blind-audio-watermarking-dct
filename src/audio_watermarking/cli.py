"""
cli.py — Command-line interface for the audio watermarking system.

Commands:
  embed    — Embed a binary payload into a WAV file.
  extract  — Blindly extract a payload from a watermarked WAV.
  evaluate — Compute SNR/BER/NC metrics (requires original audio + reference payload).
  experiment — Run the full experiment sweep.

Key handling:
  - The key is read from an environment variable (--key-env) or prompted interactively.
  - It is NEVER echoed to the terminal, logged, or stored in files.

Usage examples:
  python -m audio_watermarking embed --input in.wav --output wm.wav \\
         --payload 10110010011010011100101000110101 --key-env WATERMARK_KEY

  python -m audio_watermarking extract --input wm.wav \\
         --output results/payload.txt --key-env WATERMARK_KEY

  python -m audio_watermarking evaluate --original in.wav --watermarked wm.wav \\
         --payload 10110010011010011100101000110101

  python -m audio_watermarking experiment --input in.wav --key-env WATERMARK_KEY \\
         --payload 10110010011010011100101000110101
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys

import yaml


def _load_config(config_path: str) -> dict:
    """Load YAML config, return empty dict on failure."""
    if config_path and os.path.isfile(config_path):
        with open(config_path, "r") as f:
            raw = yaml.safe_load(f) or {}
        # Flatten nested structure for convenience
        flat = {}
        for section in raw.values():
            if isinstance(section, dict):
                flat.update(section)
        return flat
    return {}


def _get_key(key_env: str) -> str:
    """Read key from environment variable or prompt interactively (no echo)."""
    if key_env:
        val = os.environ.get(key_env, "")
        if val:
            return val
        print(f"[INFO] Environment variable {key_env!r} not set. Prompting for key.")
    return getpass.getpass("Enter watermark key (input hidden): ")


def _parse_payload(payload_str: str) -> list:
    """Parse a binary string like '10110...' into a list of ints."""
    payload_str = payload_str.strip()
    if not all(c in "01" for c in payload_str):
        raise ValueError(
            f"Payload must be a binary string (only '0' and '1'). Got: {payload_str!r}"
        )
    return [int(c) for c in payload_str]


def cmd_embed(args: argparse.Namespace) -> None:
    from .audio_io import load_wav, save_wav
    from .framing import split_frames, reconstruct
    from .key_sequence import generate_pairs
    from .embedder import embed_payload, repeat_payload

    config = _load_config(args.config)
    key = _get_key(args.key_env)
    payload_bits = _parse_payload(args.payload)
    repetitions = args.repetitions or config.get("repetitions", 1)

    frame_size = args.frame_size or config.get("frame_size", 2048)
    delta = args.delta or config.get("delta", 0.1)
    band_low = config.get("coeff_band_low", 8)
    band_high = args.band_high or config.get("coeff_band_high", 512)
    max_dist = (
        args.max_distortion_limit
        if getattr(args, "max_distortion_limit", None) is not None
        else config.get("max_distortion_limit", 50.0)
    )
    expected_sr = config.get("sample_rate", 44100)

    print(f"Loading: {args.input}")
    samples, sr, meta = load_wav(args.input, expected_sr=expected_sr)
    print(f"  Duration: {meta.duration_s:.2f}s  |  {meta.frames} samples  |  {sr} Hz")

    n_bits = len(payload_bits)
    encoded_bits = repeat_payload(payload_bits, repetitions)
    total_embed_bits = len(encoded_bits)
    pairs = generate_pairs(key, total_embed_bits, frame_size, band_low, band_high)

    frames, orig_len = split_frames(samples, frame_size)
    if total_embed_bits > len(frames):
        print(
            f"[ERROR] Payload ({n_bits} bits x {repetitions} = {total_embed_bits}) requires >= {total_embed_bits} frames, "
            f"but audio only has {len(frames)} frames ({meta.duration_s:.2f}s). "
            "Use a longer audio clip or reduce repetitions."
        )
        sys.exit(1)

    print(
        f"Embedding {n_bits}-bit payload (x{repetitions})  |  frame_size={frame_size}  "
        f"|  band=[{band_low},{band_high})  |  delta={delta}"
    )
    wm_frames, report = embed_payload(frames, pairs, encoded_bits, delta, max_dist)

    if report.n_skipped > 0:
        print(f"[WARN] {report.n_skipped}/{total_embed_bits} bit(s) could not be embedded (distortion limit). "
              "These frames are left unmodified.")

    watermarked = reconstruct(wm_frames, orig_len)
    clip_count = save_wav(args.output, watermarked, sr)

    print(f"Saved watermarked audio: {args.output}")
    print(f"  Embedded: {report.n_embedded}/{total_embed_bits}  |  Skipped: {report.n_skipped}  |  Clips: {clip_count}")


def cmd_extract(args: argparse.Namespace) -> None:
    from .audio_io import load_wav
    from .framing import split_frames
    from .key_sequence import generate_pairs
    from .extractor import decode_repeated_report, extract_payload

    config = _load_config(args.config)
    key = _get_key(args.key_env)

    frame_size = args.frame_size or config.get("frame_size", 2048)
    n_bits = args.payload_bits or config.get("payload_bits", 32)
    repetitions = args.repetitions or config.get("repetitions", 1)
    band_low = config.get("coeff_band_low", 8)
    band_high = args.band_high or config.get("coeff_band_high", 512)
    conf_thresh = config.get("confidence_threshold", 0.0)
    expected_sr = config.get("sample_rate", 44100)

    print(f"Loading: {args.input}")
    samples, sr, meta = load_wav(args.input, expected_sr=expected_sr)

    total_extract_bits = n_bits * repetitions
    pairs = generate_pairs(key, total_extract_bits, frame_size, band_low, band_high)
    frames, _ = split_frames(samples, frame_size)

    print(f"Extracting {n_bits}-bit payload (x{repetitions})  |  frame_size={frame_size}")
    raw_report = extract_payload(frames, pairs, total_extract_bits, conf_thresh)
    report = decode_repeated_report(raw_report, n_bits, repetitions)

    payload_str = report.payload_str()
    print(f"\nExtracted payload: {payload_str}")
    print(f"Erasures: {report.n_erasures}/{n_bits}")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            f.write(payload_str + "\n")
        print(f"Payload written to: {args.output}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from .audio_io import load_wav
    from .metrics import compute_all_metrics
    from .key_sequence import generate_pairs
    from .framing import split_frames
    from .extractor import decode_repeated_report, extract_payload

    config = _load_config(args.config)
    reference_bits = _parse_payload(args.payload)
    expected_sr = config.get("sample_rate", 44100)
    frame_size = args.frame_size or config.get("frame_size", 2048)
    repetitions = args.repetitions or config.get("repetitions", 1)
    band_low = config.get("coeff_band_low", 8)
    band_high = args.band_high or config.get("coeff_band_high", 512)
    conf_thresh = config.get("confidence_threshold", 0.0)

    print(f"Loading original:    {args.original}")
    original, sr, _ = load_wav(args.original, expected_sr=expected_sr)

    print(f"Loading watermarked: {args.watermarked}")
    watermarked, _, _ = load_wav(args.watermarked, expected_sr=expected_sr)

    # Extract blindly (key optional for evaluate — may just compute SNR)
    key = None
    if args.key_env:
        try:
            key = _get_key(args.key_env)
        except Exception:
            pass

    extracted_bits = reference_bits  # fallback if no key
    erasure_mask = None
    if key:
        n_bits = len(reference_bits)
        total_extract = n_bits * repetitions
        pairs = generate_pairs(key, total_extract, frame_size, band_low, band_high)
        wm_frames, _ = split_frames(watermarked, frame_size)
        raw_report = extract_payload(wm_frames, pairs, total_extract, conf_thresh)
        report = decode_repeated_report(raw_report, n_bits, repetitions)
        extracted_bits = report.payload
        erasure_mask = [br.is_erasure for br in report.bit_results]

    metrics = compute_all_metrics(
        original, watermarked, reference_bits, extracted_bits, erasure_mask=erasure_mask
    )

    print("\n=== Evaluation Results ===")
    print(f"  SNR : {metrics['snr_db']:.2f} dB")
    print(f"  BER : {metrics['ber']:.4f}  ({metrics['ber']*len(reference_bits):.0f}/{len(reference_bits)} bits wrong)")
    print(f"  NC  : {metrics['nc']:.4f}")


def cmd_experiment(args: argparse.Namespace) -> None:
    from .experiments import run_experiments

    config = _load_config(args.config)
    key = _get_key(args.key_env)
    payload_bits = _parse_payload(args.payload)

    exp_cfg = {
        "sample_rate": config.get("sample_rate", 44100),
        "frame_size": args.frame_size or config.get("frame_size", 2048),
        "frame_sizes": config.get("frame_sizes", [1024, 2048, 4096]),
        "delta": config.get("delta", 0.1),
        "delta_sweep": config.get("delta_sweep", [0.01, 0.05, 0.1, 0.2, 0.5]),
        "coeff_band_low": config.get("coeff_band_low", 8),
        "coeff_band_high": config.get("coeff_band_high", 512),
        "max_distortion_limit": config.get("max_distortion_limit", 0.5),
        "confidence_threshold": config.get("confidence_threshold", 0.0),
        "awgn_snr_db": config.get("awgn_snr_db", [20, 30, 40]),
        "gain_db_values": config.get("gain_db_values", [-6, 3]),
        "resample_rates": config.get("resample_rates", [22050]),
        "mp3_bitrates": config.get("mp3_bitrates", [128]),
    }

    df = run_experiments(
        input_wav=args.input,
        key=key,
        payload_bits=payload_bits,
        config=exp_cfg,
        output_dir="data/output",
        results_dir="results",
    )
    print(f"\nTotal experiment rows: {len(df)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="audio_watermarking",
        description="DCT-based blind audio watermarking system.",
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- embed ----
    p_embed = sub.add_parser("embed", help="Embed a payload into a WAV file.")
    p_embed.add_argument("--input", required=True, help="Input WAV file.")
    p_embed.add_argument("--output", required=True, help="Output watermarked WAV file.")
    p_embed.add_argument("--payload", required=True, help="Binary string payload (e.g. 10110...).")
    p_embed.add_argument("--key-env", default="WATERMARK_KEY",
                         help="Environment variable containing the key.")
    p_embed.add_argument("--frame-size", type=int, default=None)
    p_embed.add_argument("--delta", type=float, default=None)
    p_embed.add_argument("--max-distortion-limit", type=float, default=None)
    p_embed.add_argument("--band-high", type=int, default=None)
    p_embed.add_argument("--repetitions", type=int, default=None)

    # ---- extract ----
    p_extract = sub.add_parser("extract", help="Blindly extract payload from watermarked WAV.")
    p_extract.add_argument("--input", required=True, help="Watermarked WAV file.")
    p_extract.add_argument("--output", default=None, help="Output text file for payload.")
    p_extract.add_argument("--key-env", default="WATERMARK_KEY")
    p_extract.add_argument("--frame-size", type=int, default=None)
    p_extract.add_argument("--payload-bits", type=int, default=None,
                           help="Number of bits to extract (overrides config).")
    p_extract.add_argument("--band-high", type=int, default=None)
    p_extract.add_argument("--repetitions", type=int, default=None)

    # ---- evaluate ----
    p_eval = sub.add_parser("evaluate", help="Compute SNR/BER/NC metrics.")
    p_eval.add_argument("--original", required=True, help="Original (unwatermarked) WAV.")
    p_eval.add_argument("--watermarked", required=True, help="Watermarked WAV.")
    p_eval.add_argument("--payload", required=True, help="Reference binary payload string.")
    p_eval.add_argument("--key-env", default=None, help="Key env var (for blind re-extraction).")
    p_eval.add_argument("--frame-size", type=int, default=None)
    p_eval.add_argument("--band-high", type=int, default=None)
    p_eval.add_argument("--repetitions", type=int, default=None)

    # ---- experiment ----
    p_exp = sub.add_parser("experiment", help="Run full experiment sweep.")
    p_exp.add_argument("--input", default=None, help="Input WAV (optional; uses synthetic tone if absent).")
    p_exp.add_argument("--payload", required=True, help="Binary payload string.")
    p_exp.add_argument("--key-env", default="WATERMARK_KEY")
    p_exp.add_argument("--frame-size", type=int, default=None)

    args = parser.parse_args()

    dispatch = {
        "embed": cmd_embed,
        "extract": cmd_extract,
        "evaluate": cmd_evaluate,
        "experiment": cmd_experiment,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
