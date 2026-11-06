"""
app.py — Flask & WebSocket Server for DCT Blind Audio Watermarking Dashboard.

Features:
  - Audio file processing (WAV, MP3 conversion)
  - Interactive frame-by-frame DCT spectrum & coefficient pair visualization
  - Real-time 32-bit watermark register with BER / NC / SNR telemetry
  - Live attack simulator (AWGN, Gain, Resampling)
  - Real-time browser microphone streaming & blind watermark extraction
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
from typing import Dict, Any, List

import numpy as np
import soundfile as sf
from flask import Flask, jsonify, render_template, request, send_file
from flask_socketio import SocketIO, emit

# Ensure src/ is in python path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from audio_watermarking.audio_io import load_wav, save_wav, AudioFormatError
from audio_watermarking.framing import split_frames, reconstruct
from audio_watermarking.transforms import dct2, idct2
from audio_watermarking.key_sequence import generate_pairs
from audio_watermarking.embedder import embed_payload, embed_bit_in_frame
from audio_watermarking.extractor import extract_payload, extract_bit_from_frame
from audio_watermarking.metrics import snr_db, ber, normalized_correlation
from audio_watermarking.attacks import awgn, gain_change, resample_roundtrip

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)
app.config["SECRET_KEY"] = "audio-watermark-secret-key-2026"
socketio = SocketIO(app, cors_allowed_origins="*")

INPUT_DIR = os.path.join(ROOT_DIR, "data", "input")
OUTPUT_DIR = os.path.join(ROOT_DIR, "data", "output")
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# In-memory session state for active audio analysis
active_session: Dict[str, Any] = {
    "original_samples": None,
    "watermarked_samples": None,
    "attacked_samples": None,
    "sample_rate": 44100,
    "key": "secret-demo-key-2026",
    "payload_str": "10110010011010011100101000110101",
    "delta": 0.1,
    "distortion_limit": 50.0,
    "frame_size": 2048,
    "band_low": 8,
    "band_high": 512,
    "pairs": [],
    "orig_frames": [],
    "wm_frames": [],
    "embed_report": None,
    "extract_report": None,
    "filename": "music.wav",
}


def sanitize_audio_to_mono44k(data: np.ndarray, sr: int, target_sr: int = 44100) -> np.ndarray:
    """Convert any audio array into float64 mono 44.1 kHz."""
    if data.ndim > 1:
        data = data.mean(axis=1)

    data = data.astype(np.float64)

    # Resample if needed
    if sr != target_sr:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, target_sr)
        data = resample_poly(data, target_sr // g, sr // g)

    # Normalize if peak exceeds 0.99
    peak = np.max(np.abs(data)) if len(data) > 0 else 0.0
    if peak > 0.99:
        data = data / peak * 0.95

    return data


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/presets", methods=["GET"])
def get_presets():
    """List available audio files in data/input."""
    presets = []
    if os.path.exists(INPUT_DIR):
        for f in os.listdir(INPUT_DIR):
            if f.endswith((".wav", ".mp3")):
                presets.append(f)
    return jsonify({"presets": sorted(presets)})


@app.route("/api/process", methods=["POST"])
def process_audio():
    """Run full watermarking pipeline (framing, DCT, embedding, blind extraction)."""
    data = request.json or {}
    filename = data.get("filename", "music.wav")
    key = data.get("key", active_session["key"])
    payload_str = data.get("payload", active_session["payload_str"]).strip()
    delta = float(data.get("delta", 0.1))
    distortion_limit = float(data.get("distortion_limit", 50.0))
    frame_size = int(data.get("frame_size", 2048))
    band_low = int(data.get("band_low", 8))
    band_high = int(data.get("band_high", 512))

    filepath = os.path.join(INPUT_DIR, filename)
    if not os.path.exists(filepath):
        # Fallback to test_tone or any available file
        avail = [f for f in os.listdir(INPUT_DIR) if f.endswith((".wav", ".mp3"))]
        if not avail:
            return jsonify({"error": f"No audio files found in {INPUT_DIR}"}), 404
        filename = avail[0]
        filepath = os.path.join(INPUT_DIR, filename)

    # Load and standardize audio
    raw_samples, sr = sf.read(filepath, dtype="float64")
    samples = sanitize_audio_to_mono44k(raw_samples, sr, 44100)

    payload_bits = [int(b) for b in payload_str if b in ("0", "1")]
    n_bits = len(payload_bits)

    # Frame split
    frames, orig_len = split_frames(samples, frame_size)
    if len(frames) < n_bits:
        return jsonify({
            "error": f"Audio has only {len(frames)} frames; need at least {n_bits} frames for payload."
        }), 400

    # Key sequence PRNG pairs
    pairs = generate_pairs(key, n_bits, frame_size, band_low, band_high)

    # DCT & Embed
    wm_frames, embed_rep = embed_payload(
        frames, pairs, payload_bits, delta=delta, max_distortion_limit=distortion_limit
    )

    # Reconstruct watermarked audio & save for browser streaming
    wm_samples = reconstruct(wm_frames, orig_len)
    wm_path = os.path.join(OUTPUT_DIR, "dashboard_watermarked.wav")
    save_wav(wm_path, wm_samples, 44100)

    # Also save the clean standardized original for A/B listening
    orig_path = os.path.join(OUTPUT_DIR, "dashboard_original.wav")
    save_wav(orig_path, samples, 44100)

    # Blind Extraction (from watermarked audio without original)
    extract_rep = extract_payload(wm_frames, pairs, n_bits, confidence_threshold=0.0)

    # Metrics
    current_snr = snr_db(samples, wm_samples)
    current_ber = ber(payload_str, extract_rep.payload_str())
    current_nc = normalized_correlation(payload_str, extract_rep.payload_str())

    # Update active session state
    active_session.update({
        "original_samples": samples,
        "watermarked_samples": wm_samples,
        "attacked_samples": None,
        "sample_rate": 44100,
        "key": key,
        "payload_str": payload_str,
        "delta": delta,
        "distortion_limit": distortion_limit,
        "frame_size": frame_size,
        "band_low": band_low,
        "band_high": band_high,
        "pairs": pairs,
        "orig_frames": frames,
        "wm_frames": wm_frames,
        "embed_report": embed_rep,
        "extract_report": extract_rep,
        "filename": filename,
    })

    # Prepare per-bit summary cards for frontend
    bit_cards = []
    for i in range(n_bits):
        res = extract_rep.bit_results[i]
        emb_res = embed_rep.frame_results[i]
        bit_cards.append({
            "index": i,
            "target_bit": payload_bits[i],
            "extracted_bit": res.bit,
            "confidence": round(float(res.confidence), 5),
            "pair": list(pairs[i]),
            "embedded": bool(emb_res.embedded),
            "skip_reason": emb_res.skip_reason,
            "matched": bool(payload_bits[i] == res.bit),
        })

    return jsonify({
        "status": "success",
        "filename": filename,
        "duration_s": round(len(samples) / 44100.0, 2),
        "total_frames": len(frames),
        "n_bits": n_bits,
        "embedded_count": embed_rep.n_embedded,
        "skipped_count": embed_rep.n_skipped,
        "extracted_payload": extract_rep.payload_str(),
        "snr_db": round(float(current_snr), 2) if not np.isinf(current_snr) else 999.0,
        "ber": round(float(current_ber), 4),
        "nc": round(float(current_nc), 4),
        "bit_cards": bit_cards,
    })


@app.route("/api/frame-details/<int:idx>", methods=["GET"])
def get_frame_details(idx: int):
    """Return DCT spectra and detailed pair data for a single frame."""
    if idx < 0 or idx >= len(active_session["orig_frames"]):
        return jsonify({"error": "Invalid frame index"}), 400

    orig_f = active_session["orig_frames"][idx]
    wm_f = active_session["wm_frames"][idx]

    c_orig = dct2(orig_f)
    c_wm = dct2(wm_f)

    pair = active_session["pairs"][idx] if idx < len(active_session["pairs"]) else None
    target_bit = int(active_session["payload_str"][idx]) if idx < len(active_session["payload_str"]) else None
    emb_res = active_session["embed_report"].frame_results[idx] if active_session["embed_report"] and idx < len(active_session["embed_report"].frame_results) else None
    ext_res = active_session["extract_report"].bit_results[idx] if active_session["extract_report"] and idx < len(active_session["extract_report"].bit_results) else None

    # Downsample full 2048 DCT bins for crisp web plotting (subsample 4x -> 512 points)
    downsample_factor = 2
    dct_orig_sub = np.abs(c_orig[::downsample_factor]).tolist()
    dct_wm_sub = np.abs(c_wm[::downsample_factor]).tolist()
    indices_sub = list(range(0, len(c_orig), downsample_factor))

    pair_data = None
    if pair:
        i, j = pair
        pair_data = {
            "index_i": int(i),
            "index_j": int(j),
            "freq_i_hz": round(i * 44100 / (2 * active_session["frame_size"]), 1),
            "freq_j_hz": round(j * 44100 / (2 * active_session["frame_size"]), 1),
            "orig_a_mag": round(float(abs(c_orig[i])), 5),
            "orig_b_mag": round(float(abs(c_orig[j])), 5),
            "wm_a_mag": round(float(abs(c_wm[i])), 5),
            "wm_b_mag": round(float(abs(c_wm[j])), 5),
            "target_bit": target_bit,
            "extracted_bit": ext_res.bit if ext_res else None,
            "confidence": round(float(ext_res.confidence), 5) if ext_res else 0.0,
            "embedded": emb_res.embedded if emb_res else True,
            "skip_reason": emb_res.skip_reason if emb_res else None,
        }

    return jsonify({
        "frame_index": idx,
        "time_start_s": round(idx * active_session["frame_size"] / 44100.0, 3),
        "time_end_s": round((idx + 1) * active_session["frame_size"] / 44100.0, 3),
        "frame_size": active_session["frame_size"],
        "band_low": active_session["band_low"],
        "band_high": active_session["band_high"],
        "pair": pair_data,
        "dct_orig": dct_orig_sub,
        "dct_wm": dct_wm_sub,
        "indices": indices_sub,
    })


@app.route("/api/attack", methods=["POST"])
def apply_attack():
    """Apply an intentional attack (AWGN, Gain, Resample) and test robustness."""
    if active_session["watermarked_samples"] is None:
        return jsonify({"error": "No active watermarked audio. Run process first."}), 400

    data = request.json or {}
    attack_type = data.get("type", "none")
    wm_samples = active_session["watermarked_samples"].copy()
    orig_samples = active_session["original_samples"]
    orig_len = len(wm_samples)

    if attack_type == "awgn":
        snr_target = float(data.get("snr_db", 30.0))
        attacked = awgn(wm_samples, snr_target)
        attack_desc = f"AWGN Noise at {snr_target} dB SNR"
    elif attack_type == "gain":
        gain_db_val = float(data.get("gain_db", -3.0))
        attacked, _ = gain_change(wm_samples, gain_db_val)
        attack_desc = f"Gain Change ({gain_db_val:+.1f} dB)"
    elif attack_type == "resample":
        target_sr = int(data.get("target_sr", 22050))
        attacked = resample_roundtrip(wm_samples, 44100, target_sr)
        attack_desc = f"Resampling Roundtrip (44.1kHz -> {target_sr}Hz -> 44.1kHz)"
    else:
        attacked = wm_samples
        attack_desc = "No attack applied (Unattacked baseline)"

    attacked_path = os.path.join(OUTPUT_DIR, "dashboard_attacked.wav")
    save_wav(attacked_path, attacked, 44100)
    active_session["attacked_samples"] = attacked

    # Split attacked audio and blindly extract
    atk_frames, _ = split_frames(attacked, active_session["frame_size"])
    n_bits = len(active_session["payload_str"])
    pairs = active_session["pairs"]

    extract_rep = extract_payload(atk_frames, pairs, n_bits, confidence_threshold=0.0)

    new_ber = ber(active_session["payload_str"], extract_rep.payload_str())
    new_nc = normalized_correlation(active_session["payload_str"], extract_rep.payload_str())
    new_snr = snr_db(orig_samples, attacked)

    # Per-bit recovery status under attack
    updated_bits = []
    for i in range(n_bits):
        res = extract_rep.bit_results[i]
        tgt = int(active_session["payload_str"][i])
        updated_bits.append({
            "index": i,
            "target_bit": tgt,
            "extracted_bit": res.bit,
            "confidence": round(float(res.confidence), 5),
            "matched": bool(tgt == res.bit),
        })

    return jsonify({
        "status": "success",
        "attack_description": attack_desc,
        "extracted_payload": extract_rep.payload_str(),
        "ber": round(float(new_ber), 4),
        "nc": round(float(new_nc), 4),
        "snr_db": round(float(new_snr), 2) if not np.isinf(new_snr) else 999.0,
        "bits": updated_bits,
    })


@app.route("/api/upload", methods=["POST"])
def upload_audio():
    """Upload custom audio file and convert to mono 44.1 kHz WAV."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    safe_name = "uploaded_" + os.path.basename(file.filename).replace(" ", "_")
    target_path = os.path.join(INPUT_DIR, safe_name)

    # Read uploaded stream with soundfile
    file_bytes = io.BytesIO(file.read())
    try:
        raw_samples, sr = sf.read(file_bytes, dtype="float64")
    except Exception as e:
        return jsonify({"error": f"Failed to decode audio: {str(e)}"}), 400

    mono_44k = sanitize_audio_to_mono44k(raw_samples, sr, 44100)
    save_wav(target_path, mono_44k, 44100)

    return jsonify({
        "status": "success",
        "filename": safe_name,
        "duration_s": round(len(mono_44k) / 44100.0, 2),
    })


@app.route("/audio/<which>", methods=["GET"])
def stream_audio(which: str):
    """Serve audio files for browser HTML5 playback."""
    if which == "original":
        path = os.path.join(OUTPUT_DIR, "dashboard_original.wav")
    elif which == "watermarked":
        path = os.path.join(OUTPUT_DIR, "dashboard_watermarked.wav")
    elif which == "attacked":
        path = os.path.join(OUTPUT_DIR, "dashboard_attacked.wav")
    else:
        return "Audio not found", 404

    if not os.path.exists(path):
        return "Audio not found", 404

    return send_file(path, mimetype="audio/wav")


@app.route("/api/live-mic-chunk", methods=["POST"])
def process_live_mic():
    """Process a chunk of live microphone samples sent from browser Web Audio API."""
    data = request.json or {}
    samples_list = data.get("samples", [])
    if not samples_list or len(samples_list) < 2048:
        return jsonify({"status": "insufficient_samples", "needed": 2048}), 200

    samples = np.array(samples_list[:2048], dtype=np.float64)
    rms = float(np.sqrt(np.mean(samples ** 2)))

    # Compute DCT-II of this live frame
    coeffs = dct2(samples)

    # Test extraction against current active key sequence
    key = active_session.get("key", "secret-demo-key-2026")
    pairs = generate_pairs(key, 32, 2048, 8, 512)

    # Extract bit 0 as a live probe
    probe_pair = pairs[0]
    bit_res = extract_bit_from_frame(coeffs, probe_pair, frame_idx=0)

    return jsonify({
        "status": "processed",
        "rms": round(rms, 6),
        "probe_bit": bit_res.bit,
        "probe_confidence": round(float(bit_res.confidence), 5),
        "probe_pair": list(probe_pair),
        "ai_mag": round(float(abs(coeffs[probe_pair[0]])), 5),
        "aj_mag": round(float(abs(coeffs[probe_pair[1]])), 5),
    })


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🎧 Starting Audio Watermarking Visualizer Workbench")
    print("👉 Open in your browser: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    socketio.run(app, host="127.0.0.1", port=5000, debug=False)
