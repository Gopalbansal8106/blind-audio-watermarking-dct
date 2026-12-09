"""
app.py — Flask & WebSocket Server for DCT Blind Audio Watermarking Dashboard.

Features:
  - Audio file processing (WAV, MP3 conversion) with real 16-bit PCM reload verification
  - Interactive frame-by-frame DCT spectrum & coefficient pair visualization
  - Live attack simulator (AWGN, Gain, Resampling)
  - PC Microphone recording (WAV capture with automatic leading-silence trimming)
  - 2-PC Wi-Fi mode:
      * PC #1 (Encoder): Embeds watermark and sends ONLY watermarked.wav + framing params over HTTP
      * PC #2 (Blind Decoder): Receives watermarked.wav over Wi-Fi (or manual upload) and
        blindly recovers the payload using only its local shared key (no original audio)
"""

from __future__ import annotations

import argparse
from datetime import datetime
import io
import os
import socket
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import soundfile as sf
from flask import Flask, jsonify, render_template, request, send_file
from flask_socketio import SocketIO

# Ensure src/ is in python path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from audio_watermarking.audio_io import AudioFormatError, generate_test_tone, load_wav, save_wav
from audio_watermarking.attacks import awgn, gain_change, resample_roundtrip
from audio_watermarking.embedder import embed_payload, repeat_payload
from audio_watermarking.esp32_bridge import (
    ESP32ProtocolError,
    ESP32Watermarker,
    list_serial_ports,
    parse_mac_address,
)
from audio_watermarking.extractor import (
    decode_repeated_report,
    extract_bit_from_frame,
    extract_payload,
)
from audio_watermarking.framing import reconstruct, split_frames
from audio_watermarking.key_sequence import KeySequenceError, generate_pairs
from audio_watermarking.metrics import ber, normalized_correlation, snr_db
from audio_watermarking.transforms import dct2


def _resolve_esp32_port(requested_port: str) -> str:
    """Resolve an explicit COM port or auto-select the first connected USB ESP32."""
    port = (requested_port or "").strip()
    if port and port.lower() != "auto":
        return port
    ports = list_serial_ports()
    if not ports:
        raise ValueError("No ESP32 USB serial port detected. Connect the ESP32 and click Refresh.")
    return str(ports[0]["device"])


# Thread-safe ESP32 port coordinator & background ESP-NOW RX listener state
_esp32_lock = threading.Lock()
_esp32_rx: Dict[str, Any] = {
    "running": False,
    "port": None,
    "esp": None,
    "thread": None,
    "mac": "",
    "stop_event": None,
    "frames_rx": 0,
    "total_frames": 0,
    "last_rssi": None,
    "last_session_id": None,
    "last_error": None,
}


def _with_esp32_port(port: str, fn):
    """Run fn(esp) on port, reusing the open RX listener handle if already active on port."""
    with _esp32_lock:
        if _esp32_rx["running"] and _esp32_rx["port"] == port and _esp32_rx["esp"] is not None:
            return fn(_esp32_rx["esp"])
    with ESP32Watermarker(port) as esp:
        return fn(esp)


def _stop_esp32_rx_listener() -> None:
    """Stop any running background ESP-NOW listener and cleanly release its COM port."""
    stop_ev = _esp32_rx.get("stop_event")
    thr = _esp32_rx.get("thread")
    if stop_ev is not None:
        stop_ev.set()
    if thr is not None and thr.is_alive():
        thr.join(timeout=1.5)
    with _esp32_lock:
        esp = _esp32_rx.get("esp")
        if esp is not None:
            try:
                esp.set_rx_mode(False)
            except Exception:
                pass
            try:
                esp.close()
            except Exception:
                pass
        _esp32_rx.update({
            "running": False,
            "port": None,
            "esp": None,
            "thread": None,
            "stop_event": None,
        })


def _esp32_rx_poll_loop(port: str, stop_ev: threading.Event) -> None:
    """Poll connected Receiver ESP32 over USB for completed ESP-NOW frames and ref bits."""
    sessions: Dict[int, Dict[str, Any]] = {}
    ref_by_session: Dict[int, Dict[str, Any]] = {}
    idle_ticks = 0

    def _poll_ref_bits(esp_handle: ESP32Watermarker) -> None:
        ref_pkt = esp_handle.fetch_rx_ref_bits()
        if not ref_pkt:
            return
        r_sid = int(ref_pkt["session_id"])
        ref_by_session[r_sid] = ref_pkt
        if received_session.get("ref_session_id") == r_sid:
            r_at = datetime.now().strftime("%H:%M:%S")
            received_session.update({
                "has_ref_bits": True,
                "ref_payload": ref_pkt["payload_str"],
                "ref_encoded_bits": ref_pkt["encoded_str"],
                "ref_received_at": r_at,
            })
            socketio.emit("esp_ref_bits_received", {
                "has_ref_bits": True,
                "session_id": r_sid,
                "ref_orig_n_bits": int(ref_pkt["orig_n_bits"]),
                "ref_encoded_n_bits": int(ref_pkt["encoded_n_bits"]),
                "ref_received_at": r_at,
            })

    while not stop_ev.is_set():
        pkt = None
        try:
            with _esp32_lock:
                esp = _esp32_rx.get("esp")
                if not _esp32_rx["running"] or esp is None:
                    break
                pkt = esp.fetch_rx_frame()
                if pkt is None and (idle_ticks % 8 == 0):
                    _poll_ref_bits(esp)
        except (ESP32ProtocolError, OSError, ValueError) as exc:
            with _esp32_lock:
                _esp32_rx["last_error"] = str(exc)
                _esp32_rx["running"] = False
            break

        if pkt is None:
            idle_ticks += 1
            stop_ev.wait(0.012)
            continue
        idle_ticks = 0

        sid = int(pkt["session_id"])
        fidx = int(pkt["frame_idx"])
        tot = int(pkt["total_frames"])
        rssi = int(pkt["rssi"])
        n_samp = int(pkt["n_samples"])

        sess = sessions.get(sid)
        if sess is None or sess["total_frames"] != tot:
            sess = {
                "frames": {},
                "total_frames": tot,
                "n_samples": n_samp,
                "rssi_sum": 0,
                "count": 0,
                "band_high": pkt.get("band_high"),
                "repetitions": pkt.get("repetitions"),
                "t0": time.monotonic(),
            }
            sessions[sid] = sess

        if pkt.get("band_high"):
            sess["band_high"] = pkt["band_high"]
        if pkt.get("repetitions"):
            sess["repetitions"] = pkt["repetitions"]

        if fidx not in sess["frames"]:
            sess["frames"][fidx] = pkt["frame"]
            sess["rssi_sum"] += rssi
            sess["count"] += 1

        with _esp32_lock:
            _esp32_rx["frames_rx"] = len(sess["frames"])
            _esp32_rx["total_frames"] = tot
            _esp32_rx["last_rssi"] = rssi
            _esp32_rx["last_session_id"] = sid
            _esp32_rx["last_error"] = None

        if len(sess["frames"]) >= tot and tot > 0:
            if sid not in ref_by_session:
                try:
                    with _esp32_lock:
                        esp = _esp32_rx.get("esp")
                        if _esp32_rx["running"] and esp is not None:
                            _poll_ref_bits(esp)
                except (ESP32ProtocolError, OSError, ValueError):
                    pass

            ordered = [sess["frames"][i] for i in range(tot)]
            samples = reconstruct(ordered, tot * n_samp)
            recv_path = os.path.join(OUTPUT_DIR, "received_watermarked.wav")
            save_wav(recv_path, samples, 44100)
            reloaded, _, meta = load_wav(recv_path, expected_sr=44100, expected_channels=1)
            frames_split, _ = split_frames(reloaded, n_samp)

            avg_rssi = round(sess["rssi_sum"] / max(1, sess["count"]), 1)
            transfer_ms = round((time.monotonic() - sess["t0"]) * 1000.0, 1)
            received_at = datetime.now().strftime("%H:%M:%S")
            fname = f"espnow_session_{sid}.wav"
            sender_label = f"ESP32 ESP-NOW ({port}, avg {avg_rssi} dBm)"
            eff_band_high = sess.get("band_high") or received_session["band_high"]
            eff_reps = sess.get("repetitions") or received_session.get("repetitions", 1)
            ref_info = ref_by_session.pop(sid, None)

            received_session.update({
                "has_file": True,
                "wav_path": recv_path,
                "filename": fname,
                "sender_name": sender_label,
                "received_at": received_at,
                "duration_s": round(meta.duration_s, 2),
                "frame_size": n_samp,
                "band_high": eff_band_high,
                "repetitions": eff_reps,
                "frames": frames_split,
                "pairs": [],
                "extract_report": None,
                "raw_extract_report": None,
                "has_ref_bits": bool(ref_info),
                "ref_payload": ref_info["payload_str"] if ref_info else "",
                "ref_encoded_bits": ref_info["encoded_str"] if ref_info else "",
                "ref_session_id": sid,
                "ref_received_at": received_at if ref_info else None,
                "event_counter": received_session["event_counter"] + 1,
            })

            event_payload = {
                "has_file": True,
                "filename": fname,
                "sender_name": sender_label,
                "received_at": received_at,
                "duration_s": received_session["duration_s"],
                "frame_size": n_samp,
                "band_low": received_session["band_low"],
                "band_high": eff_band_high,
                "n_bits": int(ref_info["orig_n_bits"]) if ref_info else received_session["n_bits"],
                "repetitions": eff_reps,
                "has_ref_bits": bool(ref_info),
                "ref_orig_n_bits": int(ref_info["orig_n_bits"]) if ref_info else 0,
                "ref_encoded_n_bits": int(ref_info["encoded_n_bits"]) if ref_info else 0,
                "bytes_received": os.path.getsize(recv_path),
                "avg_rssi": avg_rssi,
                "transfer_ms": transfer_ms,
                "transport": "espnow",
                "event_counter": received_session["event_counter"],
            }
            socketio.emit("watermarked_received", event_payload)
            sessions.pop(sid, None)

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
)
app.config["SECRET_KEY"] = os.environ.get(
    "FLASK_SECRET_KEY", "audio-watermark-dashboard-local-session"
)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

INPUT_DIR = os.path.join(ROOT_DIR, "data", "input")
OUTPUT_DIR = os.path.join(ROOT_DIR, "data", "output")
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
# Ensure peer LAN / loopback transfers bypass system HTTP proxies
os.environ["NO_PROXY"] = "*"

# In-memory session state for active encoder workbench
active_session: Dict[str, Any] = {
    "original_samples": None,
    "watermarked_samples": None,
    "attacked_samples": None,
    "sample_rate": 44100,
    "key": "secret-demo-key-2026",
    "payload_str": "10110010011010011100101000110101",
    "delta": 0.1,
    "distortion_limit": 100.0,
    "frame_size": 2048,
    "band_low": 8,
    "band_high": 256,
    "repetitions": 1,
    "pairs": [],
    "orig_frames": [],
    "wm_frames": [],
    "embed_report": None,
    "extract_report": None,
    "filename": "music.wav",
}

# In-memory session state for PC #2 blind receiver / decoder
received_session: Dict[str, Any] = {
    "has_file": False,
    "wav_path": None,
    "filename": None,
    "sender_name": None,
    "received_at": None,
    "duration_s": 0.0,
    "frame_size": 2048,
    "band_low": 8,
    "band_high": 256,
    "n_bits": 32,
    "repetitions": 1,
    "frames": [],
    "pairs": [],
    "extract_report": None,
    "raw_extract_report": None,
    "has_ref_bits": False,
    "ref_payload": "",
    "ref_encoded_bits": "",
    "ref_session_id": None,
    "ref_received_at": None,
    "event_counter": 0,
    "paired_sender_name": None,
    "paired_at": None,
    "pair_counter": 0,
}


def ensure_default_audio() -> None:
    """Create a default synthetic WAV on fresh clones if data/input/ has no audio files."""
    os.makedirs(INPUT_DIR, exist_ok=True)
    existing = [f for f in os.listdir(INPUT_DIR) if f.endswith((".wav", ".mp3"))]
    if not existing:
        tone = generate_test_tone(duration_s=5.0, sample_rate=44100, amplitude=0.4)
        save_wav(os.path.join(INPUT_DIR, "test_tone.wav"), tone, 44100)


def get_lan_ip() -> str:
    """Best-effort detection of this machine's LAN IPv4 address for Wi-Fi pairing."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.settimeout(0.2)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        return ip
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def sanitize_audio_to_mono44k(
    data: np.ndarray, sr: int, target_sr: int = 44100
) -> np.ndarray:
    """Convert any audio array into float64 mono 44.1 kHz."""
    if data.ndim > 1:
        data = data.mean(axis=1)

    data = data.astype(np.float64)

    if sr != target_sr and len(data) > 0:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(sr, target_sr)
        data = resample_poly(data, target_sr // g, sr // g)

    peak = np.max(np.abs(data)) if len(data) > 0 else 0.0
    if peak > 0.99:
        data = data / peak * 0.95

    return data


def trim_leading_trailing_silence(
    samples: np.ndarray,
    sr: int = 44100,
    window_ms: int = 25,
    min_duration_s: float = 2.0,
) -> np.ndarray:
    """
    Trim leading/trailing room silence from microphone captures so the first
    32 watermarked frames land on active speech/music rather than dead air.
    """
    if len(samples) == 0:
        return samples

    win = max(1, int(sr * window_ms / 1000))
    n_wins = len(samples) // win
    if n_wins < 4:
        return samples

    trimmed_view = samples[: n_wins * win].reshape(n_wins, win)
    rms_per_win = np.sqrt(np.mean(trimmed_view ** 2, axis=1))
    peak_rms = float(np.max(rms_per_win))
    if peak_rms <= 1e-6:
        return samples

    thresh = max(0.002, peak_rms * 0.05)
    active = np.where(rms_per_win >= thresh)[0]
    if len(active) == 0:
        return samples

    start_idx = max(0, int(active[0]) * win)
    end_idx = min(len(samples), (int(active[-1]) + 1) * win)
    min_samples = int(min_duration_s * sr)
    if end_idx - start_idx < min_samples:
        # Keep enough audio from start_idx so payload still fits if recording is long enough
        end_idx = min(len(samples), start_idx + min_samples)
        if end_idx - start_idx < min_samples and len(samples) >= min_samples:
            start_idx = 0
            end_idx = len(samples)

    return samples[start_idx:end_idx]


def _validate_binary_payload(payload_str: str) -> Tuple[Optional[List[int]], Optional[str]]:
    """Validate that payload is a non-empty binary string of 0s and 1s."""
    cleaned = (payload_str or "").strip()
    if not cleaned:
        return None, "Payload cannot be empty."
    if any(c not in ("0", "1") for c in cleaned):
        return None, "Payload must contain only binary characters ('0' and '1')."
    return [int(c) for c in cleaned], None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/network-info", methods=["GET"])
def network_info():
    """Return local LAN IP and port so the user knows this PC's Wi-Fi endpoint."""
    lan_ip = get_lan_ip()
    host_header = request.host
    port = host_header.split(":")[1] if ":" in host_header else "5000"
    return jsonify({
        "lan_ip": lan_ip,
        "port": port,
        "receiver_url": f"http://{lan_ip}:{port}",
        "hostname": socket.gethostname(),
    })


@app.route("/api/presets", methods=["GET"])
def get_presets():
    """List available audio files in data/input (generating a tone on fresh clones)."""
    ensure_default_audio()
    presets = []
    if os.path.exists(INPUT_DIR):
        for f in os.listdir(INPUT_DIR):
            if f.endswith((".wav", ".mp3")):
                presets.append(f)
    return jsonify({"presets": sorted(presets)})


def _select_optimal_params(
    samples: np.ndarray,
    frames: List[np.ndarray],
    orig_len: int,
    payload_bits: List[int],
    key: str,
    frame_size: int,
    band_low: int,
    raw_band_high: Any,
    raw_repetitions: Any,
    delta: float,
    distortion_limit: float,
) -> Tuple[int, int]:
    """
    Pick the widest/highest-SNR (band_high, repetitions) combination that yields
    BER == 0.0 and 0 skipped frames after 16-bit PCM quantisation.
    """
    n_bits = len(payload_bits)
    auto_band = str(raw_band_high).lower() == "auto"
    auto_reps = str(raw_repetitions).lower() == "auto"

    band_candidates = [128, 256, 512] if auto_band else [int(raw_band_high)]
    if auto_reps:
        rep_candidates = [3, 1] if len(frames) >= 3 * n_bits else [1]
    else:
        rep_candidates = [int(raw_repetitions)]

    best_score = None
    best_choice = (band_candidates[0], rep_candidates[0])

    for reps in rep_candidates:
        encoded_bits = repeat_payload(payload_bits, reps)
        total_embed = len(encoded_bits)
        if len(frames) < total_embed:
            continue

        for bh in band_candidates:
            try:
                pairs = generate_pairs(key, total_embed, frame_size, band_low, bh)
            except KeySequenceError:
                continue

            wm_frames, embed_rep = embed_payload(
                frames, pairs, encoded_bits, delta=delta, max_distortion_limit=distortion_limit
            )
            wm_s = reconstruct(wm_frames, orig_len)
            # Simulate exact 16-bit PCM WAV quantisation in memory
            pcm16_s = np.clip(np.round(wm_s * 32767.0), -32768.0, 32767.0) / 32767.0
            rel_frames, _ = split_frames(pcm16_s, frame_size)

            raw_ext = extract_payload(rel_frames, pairs, total_embed, confidence_threshold=0.0)
            ext_rep = decode_repeated_report(raw_ext, n_bits, reps)
            cur_ber = ber(payload_bits, ext_rep.payload)
            cur_snr = snr_db(samples, pcm16_s)

            # Probe 20 dB (heavy) and 30 dB (mild) AWGN resilience so Auto prioritizes
            # noise-safe low-mid bands over weak high-frequency bands.
            awgn_bers = []
            for probe_db in (20.0, 30.0):
                probe_s = awgn(pcm16_s, probe_db)
                probe_frames, _ = split_frames(probe_s, frame_size)
                probe_raw = extract_payload(probe_frames, pairs, total_embed, confidence_threshold=0.0)
                probe_rep = decode_repeated_report(probe_raw, n_bits, reps)
                awgn_bers.append(round(float(ber(payload_bits, probe_rep.payload)), 6))

            awgn_20_ber, awgn_30_ber = awgn_bers

            if cur_ber == 0.0 and awgn_20_ber == 0.0 and awgn_30_ber == 0.0 and embed_rep.n_skipped == 0:
                return bh, reps

            # Lowest clean BER, lowest 20 dB BER, lowest 30 dB BER, lowest skips, highest SNR wins
            score = (
                round(float(cur_ber), 6),
                awgn_20_ber,
                awgn_30_ber,
                embed_rep.n_skipped,
                -float(cur_snr if not np.isnan(cur_snr) else -999.0),
            )
            if best_score is None or score < best_score:
                best_score = score
                best_choice = (bh, reps)

    return best_choice


def _summarize_flip_metrics(
    ref_bits: Optional[List[int]],
    raw_extract_rep: Any,
    extract_rep: Any,
    repetitions: int,
) -> Dict[str, Any]:
    """Compute final bit flips, raw frame flips before majority voting, and healed errors."""
    if ref_bits is None:
        return {
            "has_reference": False,
            "raw_flips": None,
            "raw_total": len(raw_extract_rep.bit_results),
            "final_flips": None,
            "healed_flips": None,
            "flipped_bits": [],
            "expected_payload": None,
        }

    n_bits = len(ref_bits)
    flipped_bits = []
    for i, br in enumerate(extract_rep.bit_results[:n_bits]):
        if br.is_erasure or br.bit != ref_bits[i]:
            flipped_bits.append({
                "index": i,
                "label": f"B{i:02d}",
                "expected": int(ref_bits[i]),
                "extracted": int(br.bit),
                "is_erasure": bool(br.is_erasure),
                "confidence": round(float(br.confidence), 5),
            })

    raw_flips = sum(
        1
        for idx, br in enumerate(raw_extract_rep.bit_results)
        if br.is_erasure or br.bit != ref_bits[idx % n_bits]
    )
    final_flips = len(flipped_bits)
    healed_flips = max(0, raw_flips - final_flips) if repetitions > 1 else 0
    return {
        "has_reference": True,
        "raw_flips": raw_flips,
        "raw_total": len(raw_extract_rep.bit_results),
        "final_flips": final_flips,
        "healed_flips": healed_flips,
        "flipped_bits": flipped_bits,
        "expected_payload": "".join(str(b) for b in ref_bits),
    }


@app.route("/api/process", methods=["POST"])
def process_audio():
    """Run full watermarking pipeline (framing, DCT, embed, 16-bit WAV reload, blind extract)."""
    data = request.json or {}
    filename = data.get("filename", "music.wav")
    key = str(data.get("key", active_session["key"]))
    payload_str = str(data.get("payload", active_session["payload_str"])).strip()
    delta = float(data.get("delta", 0.1))
    distortion_limit = float(data.get("distortion_limit", 100.0))
    frame_size = int(data.get("frame_size", 2048))
    band_low = int(data.get("band_low", 8))
    raw_band_high = data.get("band_high", "auto")
    raw_repetitions = data.get("repetitions", "auto")
    compute_engine = str(data.get("compute_engine", "python")).strip().lower()
    esp32_port = str(data.get("esp32_port", "")).strip()
    peer_mac = str(data.get("peer_mac", "")).strip()

    if compute_engine not in ("python", "esp32", "esp32_espnow"):
        return jsonify({"error": f"Unsupported compute_engine: {compute_engine}"}), 400

    auto_band = str(raw_band_high).lower() == "auto"
    auto_reps = str(raw_repetitions).lower() == "auto"

    if not auto_reps:
        rep_val = int(raw_repetitions)
        if rep_val < 1 or rep_val > 7:
            return jsonify({"error": "Repetitions must be between 1 and 7."}), 400

    if not key:
        return jsonify({"error": "PRNG Shared Key cannot be empty."}), 400

    payload_bits, err = _validate_binary_payload(payload_str)
    if err:
        return jsonify({"error": err}), 400
    assert payload_bits is not None
    n_bits = len(payload_bits)

    filepath = os.path.join(INPUT_DIR, os.path.basename(filename))
    if not os.path.exists(filepath):
        avail = [f for f in os.listdir(INPUT_DIR) if f.endswith((".wav", ".mp3"))]
        if not avail:
            return jsonify({"error": f"No audio files found in {INPUT_DIR}"}), 404
        filename = avail[0]
        filepath = os.path.join(INPUT_DIR, filename)

    raw_samples, sr = sf.read(filepath, dtype="float64")
    samples = sanitize_audio_to_mono44k(raw_samples, sr, 44100)

    try:
        frames, orig_len = split_frames(samples, frame_size)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    min_req = n_bits if auto_reps else n_bits * int(raw_repetitions)
    if len(frames) < min_req:
        min_sec = min_req * frame_size / 44100.0
        reps_label = 1 if auto_reps else int(raw_repetitions)
        return jsonify({
            "error": (
                f"{reps_label}x repetition for {n_bits} bits needs {min_req} frames "
                f"(~{min_sec:.2f}s), but audio only has {len(frames)} frames ({len(samples)/44100:.2f}s). "
                f"Switch to 1x Single Pass or use a longer clip."
            )
        }), 400

    band_high, repetitions = _select_optimal_params(
        samples=samples,
        frames=frames,
        orig_len=orig_len,
        payload_bits=payload_bits,
        key=key,
        frame_size=frame_size,
        band_low=band_low,
        raw_band_high=raw_band_high,
        raw_repetitions=raw_repetitions,
        delta=delta,
        distortion_limit=distortion_limit,
    )

    encoded_bits = repeat_payload(payload_bits, repetitions)
    total_embed_bits = len(encoded_bits)

    try:
        pairs = generate_pairs(key, total_embed_bits, frame_size, band_low, band_high)
    except KeySequenceError as exc:
        return jsonify({"error": str(exc)}), 400

    wm_path = os.path.join(OUTPUT_DIR, "dashboard_watermarked.wav")
    orig_path = os.path.join(OUTPUT_DIR, "dashboard_original.wav")
    hw_stats = None

    if compute_engine == "esp32":
        try:
            port = _resolve_esp32_port(esp32_port)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        try:
            def _do_esp32_local(esp):
                wm_f, emb_r, emb_h = esp.embed_payload(
                    frames,
                    pairs,
                    encoded_bits,
                    delta=delta,
                    max_distortion_limit=distortion_limit,
                )
                wm_s = reconstruct(wm_f, orig_len)
                c_count = save_wav(wm_path, wm_s, 44100)
                save_wav(orig_path, samples, 44100)
                rel_wm, _, _ = load_wav(wm_path, expected_sr=44100)
                rel_f, _ = split_frames(rel_wm, frame_size)
                raw_ext, ext_h = esp.extract_payload(
                    rel_f, pairs, total_embed_bits, confidence_threshold=0.0
                )
                return wm_f, emb_r, emb_h, c_count, rel_wm, rel_f, raw_ext, ext_h

            wm_frames, embed_rep, embed_hw, clip_count, reloaded_wm, reloaded_frames, raw_extract_rep, extract_hw = _with_esp32_port(
                port, _do_esp32_local
            )
        except (ESP32ProtocolError, OSError, ValueError) as exc:
            return jsonify({"error": f"ESP32 hardware error ({port}): {exc}"}), 502

        hw_stats = {
            "engine": "esp32",
            "transport": "usb",
            "port": embed_hw["port"],
            "cpu_mhz": embed_hw["cpu_mhz"],
            "mac": embed_hw["mac"],
            "free_heap": extract_hw["free_heap"],
            "embed_ms_per_frame": embed_hw["mean_proc_ms"],
            "extract_ms_per_frame": extract_hw["mean_proc_ms"],
            "total_proc_ms": round(
                float(embed_hw["total_proc_ms"]) + float(extract_hw["total_proc_ms"]), 2
            ),
        }
    elif compute_engine == "esp32_espnow":
        try:
            port = _resolve_esp32_port(esp32_port)
            if not peer_mac:
                raise ValueError("Receiver ESP32 Peer MAC address is required for ESP-NOW transfer.")
            parse_mac_address(peer_mac)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        try:
            def _do_espnow_tx(esp):
                return esp.wireless_embed_and_send_payload(
                    peer_mac=peer_mac,
                    frames=frames,
                    pairs=pairs,
                    payload_bits=encoded_bits,
                    delta=delta,
                    max_distortion_limit=distortion_limit,
                    band_high=band_high,
                    repetitions=repetitions,
                    orig_n_bits=n_bits,
                )

            wm_frames, embed_rep, tx_hw = _with_esp32_port(port, _do_espnow_tx)
        except (ESP32ProtocolError, OSError, ValueError) as exc:
            return jsonify({"error": f"ESP32 ESP-NOW error ({port}): {exc}"}), 502

        wm_samples = reconstruct(wm_frames, orig_len)
        clip_count = save_wav(wm_path, wm_samples, 44100)
        save_wav(orig_path, samples, 44100)

        reloaded_wm, _, _ = load_wav(wm_path, expected_sr=44100)
        reloaded_frames, _ = split_frames(reloaded_wm, frame_size)
        raw_extract_rep = extract_payload(
            reloaded_frames, pairs, total_embed_bits, confidence_threshold=0.0
        )

        hw_stats = {
            "engine": "esp32_espnow",
            "transport": "espnow",
            "port": tx_hw["port"],
            "cpu_mhz": tx_hw["cpu_mhz"],
            "mac": tx_hw["mac"],
            "peer_mac": tx_hw["peer_mac"],
            "session_id": tx_hw["session_id"],
            "frames_sent": tx_hw["frames_sent"],
            "packets_sent": tx_hw["packets_sent"],
            "retries": tx_hw["retries"],
            "embed_ms_per_frame": tx_hw["mean_proc_ms"],
            "rf_ms_per_frame": tx_hw["rf_ms_per_frame"],
            "rf_total_ms": tx_hw["rf_total_ms"],
            "total_proc_ms": round(float(tx_hw["total_proc_ms"]) + float(tx_hw["rf_total_ms"]), 2),
        }
    else:
        wm_frames, embed_rep = embed_payload(
            frames, pairs, encoded_bits, delta=delta, max_distortion_limit=distortion_limit
        )

        wm_samples = reconstruct(wm_frames, orig_len)
        clip_count = save_wav(wm_path, wm_samples, 44100)
        save_wav(orig_path, samples, 44100)

        # Reload from actual 16-bit PCM WAV so extraction reflects real WAV quantisation
        reloaded_wm, _, _ = load_wav(wm_path, expected_sr=44100)
        reloaded_frames, _ = split_frames(reloaded_wm, frame_size)

        raw_extract_rep = extract_payload(
            reloaded_frames, pairs, total_embed_bits, confidence_threshold=0.0
        )

    extract_rep = decode_repeated_report(raw_extract_rep, n_bits, repetitions)
    erasure_mask = [br.is_erasure for br in extract_rep.bit_results]

    current_snr = snr_db(samples, reloaded_wm)
    current_ber = ber(payload_bits, extract_rep.payload, erasure_mask=erasure_mask)
    current_nc = normalized_correlation(payload_bits, extract_rep.payload)

    active_session.update({
        "original_samples": samples,
        "watermarked_samples": reloaded_wm,
        "attacked_samples": None,
        "sample_rate": 44100,
        "key": key,
        "payload_str": payload_str,
        "delta": delta,
        "distortion_limit": distortion_limit,
        "frame_size": frame_size,
        "band_low": band_low,
        "band_high": band_high,
        "repetitions": repetitions,
        "pairs": pairs,
        "orig_frames": frames,
        "wm_frames": reloaded_frames,
        "embed_report": embed_rep,
        "extract_report": extract_rep,
        "filename": filename,
    })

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
            "matched": bool(payload_bits[i] == res.bit and not res.is_erasure),
        })

    return jsonify({
        "status": "success",
        "filename": filename,
        "duration_s": round(len(samples) / 44100.0, 2),
        "total_frames": len(frames),
        "n_bits": n_bits,
        "repetitions": repetitions,
        "total_embed_bits": total_embed_bits,
        "band_low": band_low,
        "band_high": band_high,
        "auto_band": auto_band,
        "auto_reps": auto_reps,
        "embedded_count": embed_rep.n_embedded,
        "skipped_count": embed_rep.n_skipped,
        "clip_count": clip_count,
        "extracted_payload": extract_rep.payload_str(),
        "snr_db": round(float(current_snr), 2) if not np.isinf(current_snr) else 999.0,
        "ber": round(float(current_ber), 4),
        "nc": round(float(current_nc), 4),
        "compute_engine": compute_engine,
        "hw_stats": hw_stats,
        "flip_summary": _summarize_flip_metrics(payload_bits, raw_extract_rep, extract_rep, repetitions),
        "bit_cards": bit_cards,
    })


def _build_frame_spectrum_payload(
    idx: int,
    orig_frame: Optional[np.ndarray],
    wm_frame: np.ndarray,
    pair: Optional[Tuple[int, int]],
    frame_size: int,
    band_low: int,
    band_high: int,
    target_bit: Optional[int] = None,
    emb_res: Any = None,
    ext_res: Any = None,
) -> Dict[str, Any]:
    """Serialize DCT spectrum and pair metrics for charting."""
    c_wm = dct2(wm_frame)
    c_orig = dct2(orig_frame) if orig_frame is not None else None

    downsample_factor = 2
    dct_wm_sub = np.abs(c_wm[::downsample_factor]).tolist()
    dct_orig_sub = np.abs(c_orig[::downsample_factor]).tolist() if c_orig is not None else None
    indices_sub = list(range(0, len(c_wm), downsample_factor))

    pair_data = None
    if pair:
        i, j = pair
        pair_data = {
            "index_i": int(i),
            "index_j": int(j),
            "freq_i_hz": round(i * 44100 / (2 * frame_size), 1),
            "freq_j_hz": round(j * 44100 / (2 * frame_size), 1),
            "orig_a_mag": round(float(abs(c_orig[i])), 5) if c_orig is not None else None,
            "orig_b_mag": round(float(abs(c_orig[j])), 5) if c_orig is not None else None,
            "wm_a_mag": round(float(abs(c_wm[i])), 5),
            "wm_b_mag": round(float(abs(c_wm[j])), 5),
            "target_bit": target_bit,
            "extracted_bit": ext_res.bit if ext_res else None,
            "confidence": round(float(ext_res.confidence), 5) if ext_res else 0.0,
            "embedded": emb_res.embedded if emb_res else True,
            "skip_reason": emb_res.skip_reason if emb_res else None,
        }

    return {
        "frame_index": idx,
        "time_start_s": round(idx * frame_size / 44100.0, 3),
        "time_end_s": round((idx + 1) * frame_size / 44100.0, 3),
        "frame_size": frame_size,
        "band_low": band_low,
        "band_high": band_high,
        "pair": pair_data,
        "dct_orig": dct_orig_sub,
        "dct_wm": dct_wm_sub,
        "indices": indices_sub,
    }


@app.route("/api/frame-details/<int:idx>", methods=["GET"])
def get_frame_details(idx: int):
    """Return DCT spectra and detailed pair data for a single encoder frame."""
    if idx < 0 or idx >= len(active_session["orig_frames"]):
        return jsonify({"error": "Invalid frame index"}), 400

    pair = active_session["pairs"][idx] if idx < len(active_session["pairs"]) else None
    target_bit = (
        int(active_session["payload_str"][idx])
        if idx < len(active_session["payload_str"])
        else None
    )
    emb_res = (
        active_session["embed_report"].frame_results[idx]
        if active_session["embed_report"]
        and idx < len(active_session["embed_report"].frame_results)
        else None
    )
    ext_res = (
        active_session["extract_report"].bit_results[idx]
        if active_session["extract_report"]
        and idx < len(active_session["extract_report"].bit_results)
        else None
    )

    return jsonify(
        _build_frame_spectrum_payload(
            idx=idx,
            orig_frame=active_session["orig_frames"][idx],
            wm_frame=active_session["wm_frames"][idx],
            pair=pair,
            frame_size=active_session["frame_size"],
            band_low=active_session["band_low"],
            band_high=active_session["band_high"],
            target_bit=target_bit,
            emb_res=emb_res,
            ext_res=ext_res,
        )
    )


@app.route("/api/attack", methods=["POST"])
def apply_attack():
    """Apply an intentional attack (AWGN, Gain, Resample) and test robustness."""
    if active_session["watermarked_samples"] is None:
        return jsonify({"error": "No active watermarked audio. Run process first."}), 400

    data = request.json or {}
    attack_type = data.get("type", "none")
    wm_samples = active_session["watermarked_samples"].copy()
    orig_samples = active_session["original_samples"]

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
    reloaded_atk, _, _ = load_wav(attacked_path, expected_sr=44100)
    active_session["attacked_samples"] = reloaded_atk

    atk_frames, _ = split_frames(reloaded_atk, active_session["frame_size"])
    payload_bits = [int(b) for b in active_session["payload_str"]]
    n_bits = len(payload_bits)
    repetitions = int(active_session.get("repetitions", 1))
    pairs = active_session["pairs"]

    raw_extract_rep = extract_payload(
        atk_frames, pairs, n_bits * repetitions, confidence_threshold=0.0
    )
    extract_rep = decode_repeated_report(raw_extract_rep, n_bits, repetitions)
    erasure_mask = [br.is_erasure for br in extract_rep.bit_results]

    new_ber = ber(payload_bits, extract_rep.payload, erasure_mask=erasure_mask)
    new_nc = normalized_correlation(payload_bits, extract_rep.payload)
    new_snr = snr_db(orig_samples, reloaded_atk)

    updated_bits = []
    for i in range(n_bits):
        res = extract_rep.bit_results[i]
        tgt = payload_bits[i]
        updated_bits.append({
            "index": i,
            "target_bit": tgt,
            "extracted_bit": res.bit,
            "confidence": round(float(res.confidence), 5),
            "matched": bool(tgt == res.bit and not res.is_erasure),
        })

    return jsonify({
        "status": "success",
        "attack_description": attack_desc,
        "extracted_payload": extract_rep.payload_str(),
        "ber": round(float(new_ber), 4),
        "nc": round(float(new_nc), 4),
        "snr_db": round(float(new_snr), 2) if not np.isinf(new_snr) else 999.0,
        "repetitions": repetitions,
        "flip_summary": _summarize_flip_metrics(payload_bits, raw_extract_rep, extract_rep, repetitions),
        "bits": updated_bits,
    })


@app.route("/api/attack-matrix", methods=["POST"])
def run_attack_matrix():
    """Evaluate active watermarked audio across clean, multi-level AWGN, gain, and resample attacks."""
    if active_session["watermarked_samples"] is None:
        return jsonify({"error": "No active watermarked audio. Run Embed & Extract first."}), 400

    wm = active_session["watermarked_samples"]
    orig = active_session["original_samples"]
    frame_size = int(active_session["frame_size"])
    payload_bits = [int(b) for b in active_session["payload_str"]]
    n_bits = len(payload_bits)
    repetitions = int(active_session.get("repetitions", 1))
    pairs = active_session["pairs"]

    cases = [
        ("Clean Baseline", wm),
        ("AWGN Noise (30 dB)", awgn(wm, 30.0)),
        ("AWGN Noise (25 dB)", awgn(wm, 25.0)),
        ("AWGN Noise (20 dB)", awgn(wm, 20.0)),
        ("Gain (-3 dB)", gain_change(wm, -3.0)[0]),
        ("Resample (22.05 kHz)", resample_roundtrip(wm, 44100, 22050)),
    ]

    rows = []
    for label, atk_raw in cases:
        pcm16 = np.clip(np.round(atk_raw * 32767.0), -32768.0, 32767.0) / 32767.0
        atk_frames, _ = split_frames(pcm16, frame_size)
        raw_rep = extract_payload(atk_frames, pairs, n_bits * repetitions, confidence_threshold=0.0)
        dec_rep = decode_repeated_report(raw_rep, n_bits, repetitions)
        cur_ber = ber(payload_bits, dec_rep.payload)
        cur_nc = normalized_correlation(payload_bits, dec_rep.payload)
        cur_snr = snr_db(orig, pcm16)
        flip = _summarize_flip_metrics(payload_bits, raw_rep, dec_rep, repetitions)
        rows.append({
            "label": label,
            "snr_db": round(float(cur_snr), 2) if not np.isinf(cur_snr) else 999.0,
            "ber": round(float(cur_ber), 4),
            "nc": round(float(cur_nc), 4),
            "raw_flips": flip["raw_flips"],
            "raw_total": flip["raw_total"],
            "healed_flips": flip["healed_flips"],
            "final_flips": flip["final_flips"],
            "flipped_labels": [fb["label"] for fb in flip["flipped_bits"]],
        })

    return jsonify({
        "status": "success",
        "band_high": active_session["band_high"],
        "repetitions": repetitions,
        "rows": rows,
    })


@app.route("/api/upload", methods=["POST"])
def upload_audio():
    """Upload custom audio file (or mic recording) and convert to mono 44.1 kHz WAV."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    trim_silence_flag = str(request.form.get("trim_silence", "false")).lower() == "true"

    base = os.path.basename(file.filename).replace(" ", "_")
    stem, _ = os.path.splitext(base)
    prefix = "mic_" if trim_silence_flag and not stem.startswith("mic_") else "uploaded_"
    if stem.startswith("mic_") or stem.startswith("uploaded_"):
        prefix = ""
    safe_name = f"{prefix}{stem}.wav"
    target_path = os.path.join(INPUT_DIR, safe_name)

    file_bytes = io.BytesIO(file.read())
    try:
        raw_samples, sr = sf.read(file_bytes, dtype="float64")
    except Exception as exc:
        return jsonify({"error": f"Failed to decode audio: {str(exc)}"}), 400

    mono_44k = sanitize_audio_to_mono44k(raw_samples, sr, 44100)
    if trim_silence_flag:
        mono_44k = trim_leading_trailing_silence(mono_44k, sr=44100, min_duration_s=2.0)

    save_wav(target_path, mono_44k, 44100)

    return jsonify({
        "status": "success",
        "filename": safe_name,
        "duration_s": round(len(mono_44k) / 44100.0, 2),
        "trimmed_silence": trim_silence_flag,
    })


# --------------------------------------------------------------------------
# 2-PC Wi-Fi Pairing, Transfer & Blind Decoder Endpoints
# --------------------------------------------------------------------------

@app.route("/api/ping", methods=["GET"])
def ping_receiver():
    """Lightweight reachability check for 2-PC Wi-Fi pairing."""
    lan_ip = get_lan_ip()
    host_header = request.host
    port = host_header.split(":")[1] if ":" in host_header else "5000"
    return jsonify({
        "status": "ready",
        "hostname": socket.gethostname(),
        "lan_ip": lan_ip,
        "port": port,
    })


@app.route("/api/pair", methods=["POST"])
def pair_with_sender():
    """Register an incoming Sender PC connection on this Receiver dashboard."""
    data = request.json or {}
    sender_name = str(data.get("sender_name", request.remote_addr or "Sender PC")).strip()
    paired_at = datetime.now().strftime("%H:%M:%S")
    received_session["paired_sender_name"] = sender_name
    received_session["paired_at"] = paired_at
    received_session["pair_counter"] += 1

    pair_payload = {
        "status": "paired",
        "sender_name": sender_name,
        "receiver_hostname": socket.gethostname(),
        "receiver_ip": get_lan_ip(),
        "paired_at": paired_at,
        "pair_counter": received_session["pair_counter"],
    }
    socketio.emit("peer_paired", pair_payload)
    return jsonify(pair_payload)


@app.route("/api/connect-peer", methods=["POST"])
def connect_peer():
    """Verify Wi-Fi reachability of Receiver PC and register pairing."""
    data = request.json or {}
    peer_url = str(data.get("peer_url", "")).strip().rstrip("/")

    if not peer_url or not peer_url.startswith(("http://", "https://")):
        return jsonify({
            "error": "Enter a valid Receiver PC URL starting with http:// (e.g. http://192.168.1.25:5000)."
        }), 400

    try:
        ping_resp = requests.get(f"{peer_url}/api/ping", timeout=5)
        if ping_resp.status_code >= 400:
            return jsonify({"error": f"Receiver PC returned HTTP {ping_resp.status_code}"}), 502
        ping_data = ping_resp.json()

        pair_resp = requests.post(
            f"{peer_url}/api/pair",
            json={"sender_name": socket.gethostname()},
            timeout=5,
        )
        pair_data = pair_resp.json() if pair_resp.status_code < 400 else {}
    except requests.exceptions.RequestException as exc:
        return jsonify({
            "error": (
                f"Cannot reach {peer_url}. Ensure both PCs are on the same Wi-Fi/hotspot "
                f"and allow Python through Windows Firewall on port 5000. ({exc})"
            )
        }), 502

    return jsonify({
        "status": "connected",
        "peer_url": peer_url,
        "receiver_hostname": ping_data.get("hostname", "Receiver PC"),
        "receiver_ip": ping_data.get("lan_ip", ""),
        "paired_at": pair_data.get("paired_at", datetime.now().strftime("%H:%M:%S")),
    })


@app.route("/api/send-to-peer", methods=["POST"])
def send_to_peer():
    """
    PC #1 -> PC #2 over Wi-Fi:
    Sends ONLY the watermarked WAV file and public framing metadata
    (frame_size, band_low, band_high, n_bits). NEVER sends original audio,
    secret key, or payload bits.
    """
    data = request.json or {}
    peer_url = str(data.get("peer_url", "")).strip().rstrip("/")
    use_attacked = bool(data.get("use_attacked", False))

    if not peer_url or not peer_url.startswith(("http://", "https://")):
        return jsonify({
            "error": "Enter a valid Receiver PC URL starting with http:// (e.g. http://192.168.1.25:5000)."
        }), 400

    wav_path = os.path.join(
        OUTPUT_DIR,
        "dashboard_attacked.wav" if use_attacked else "dashboard_watermarked.wav",
    )
    if not os.path.exists(wav_path):
        return jsonify({"error": "No watermarked audio ready. Click 'Embed & Extract' first."}), 400

    target_endpoint = f"{peer_url}/api/receive-watermarked"
    n_bits = len(active_session.get("payload_str", "")) or 32

    try:
        with open(wav_path, "rb") as f:
            files = {"file": ("watermarked_transfer.wav", f, "audio/wav")}
            form_data = {
                "frame_size": str(active_session["frame_size"]),
                "band_low": str(active_session["band_low"]),
                "band_high": str(active_session["band_high"]),
                "n_bits": str(n_bits),
                "repetitions": str(active_session.get("repetitions", 1)),
                "sender_name": socket.gethostname(),
            }
            resp = requests.post(target_endpoint, files=files, data=form_data, timeout=15)
    except requests.exceptions.RequestException as exc:
        return jsonify({
            "error": f"Could not reach Receiver PC at {peer_url}: {str(exc)}"
        }), 502

    if resp.status_code >= 400:
        try:
            err_msg = resp.json().get("error", resp.text)
        except Exception:
            err_msg = resp.text
        return jsonify({"error": f"Receiver PC rejected transfer: {err_msg}"}), resp.status_code

    return jsonify({
        "status": "sent",
        "peer_url": peer_url,
        "bytes_sent": os.path.getsize(wav_path),
        "receiver_response": resp.json(),
    })


@app.route("/api/receive-watermarked", methods=["POST"])
def receive_watermarked():
    """
    PC #2 Receiver Endpoint:
    Accepts ONLY a watermarked WAV file + public framing params from PC #1.
    Saves it and notifies connected browser tabs on PC #2 via Socket.IO.
    """
    if "file" not in request.files:
        return jsonify({"error": "No watermarked WAV file provided."}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    frame_size = int(request.form.get("frame_size", 2048))
    band_low = int(request.form.get("band_low", 8))
    band_high = int(request.form.get("band_high", 256))
    n_bits = int(request.form.get("n_bits", 32))
    repetitions = int(request.form.get("repetitions", 1))
    sender_name = str(request.form.get("sender_name", request.remote_addr or "Peer PC"))

    raw_bytes = file.read()
    recv_path = os.path.join(OUTPUT_DIR, "received_watermarked.wav")
    with open(recv_path, "wb") as out_f:
        out_f.write(raw_bytes)

    try:
        samples, sr, meta = load_wav(recv_path, expected_sr=44100, expected_channels=1)
    except AudioFormatError as exc:
        return jsonify({"error": f"Invalid WAV format received: {str(exc)}"}), 400

    frames, _ = split_frames(samples, frame_size)
    received_at = datetime.now().strftime("%H:%M:%S")

    received_session.update({
        "has_file": True,
        "wav_path": recv_path,
        "filename": os.path.basename(file.filename),
        "sender_name": sender_name,
        "received_at": received_at,
        "duration_s": round(meta.duration_s, 2),
        "frame_size": frame_size,
        "band_low": band_low,
        "band_high": band_high,
        "n_bits": n_bits,
        "repetitions": repetitions,
        "frames": frames,
        "pairs": [],
        "extract_report": None,
        "event_counter": received_session["event_counter"] + 1,
    })

    event_payload = {
        "has_file": True,
        "filename": received_session["filename"],
        "sender_name": sender_name,
        "received_at": received_at,
        "duration_s": received_session["duration_s"],
        "frame_size": frame_size,
        "band_low": band_low,
        "band_high": band_high,
        "n_bits": n_bits,
        "repetitions": repetitions,
        "bytes_received": len(raw_bytes),
        "event_counter": received_session["event_counter"],
    }
    socketio.emit("watermarked_received", event_payload)

    return jsonify({"status": "received", **event_payload})


@app.route("/api/received-latest", methods=["GET"])
def get_received_latest():
    """Return metadata for the latest received watermarked WAV and paired sender status."""
    return jsonify({
        "has_file": received_session["has_file"],
        "filename": received_session["filename"],
        "sender_name": received_session["sender_name"],
        "received_at": received_session["received_at"],
        "duration_s": received_session["duration_s"],
        "frame_size": received_session["frame_size"],
        "band_low": received_session["band_low"],
        "band_high": received_session["band_high"],
        "n_bits": received_session["n_bits"],
        "repetitions": received_session["repetitions"],
        "has_ref_bits": bool(received_session.get("has_ref_bits")),
        "ref_orig_n_bits": len(received_session.get("ref_payload", "")),
        "ref_encoded_n_bits": len(received_session.get("ref_encoded_bits", "")),
        "ref_received_at": received_session.get("ref_received_at"),
        "event_counter": received_session["event_counter"],
        "paired_sender_name": received_session["paired_sender_name"],
        "paired_at": received_session["paired_at"],
        "pair_counter": received_session["pair_counter"],
    })


@app.route("/api/blind-decode", methods=["POST"])
def blind_decode():
    """
    PC #2 Blind Decoder:
    Extracts watermark strictly from the received/uploaded watermarked WAV + shared key.
    Zero access to original audio. An optional reference_payload may be passed
    strictly for post-hoc BER/NC verification in demos.
    """
    key = ""
    frame_size = received_session["frame_size"]
    band_low = received_session["band_low"]
    band_high = received_session["band_high"]
    n_bits = received_session["n_bits"]
    repetitions = int(received_session.get("repetitions", 1))
    conf_thresh = 0.0
    reference_payload = ""
    compute_engine = "python"
    esp32_port = ""

    if request.files and "file" in request.files and request.files["file"].filename:
        up_file = request.files["file"]
        key = str(request.form.get("key", "")).strip()
        frame_size = int(request.form.get("frame_size", 2048))
        band_low = int(request.form.get("band_low", 8))
        band_high = int(request.form.get("band_high", 256))
        n_bits = int(request.form.get("n_bits", 32))
        repetitions = int(request.form.get("repetitions", 1))
        conf_thresh = float(request.form.get("confidence_threshold", 0.0))
        reference_payload = str(request.form.get("reference_payload", "")).strip()
        compute_engine = str(request.form.get("compute_engine", "python")).strip().lower()
        esp32_port = str(request.form.get("esp32_port", "")).strip()

        recv_path = os.path.join(OUTPUT_DIR, "received_watermarked.wav")
        raw_bytes = up_file.read()
        with open(recv_path, "wb") as out_f:
            out_f.write(raw_bytes)

        try:
            samples, _, meta = load_wav(recv_path, expected_sr=44100, expected_channels=1)
        except AudioFormatError as exc:
            return jsonify({"error": f"WAV validation failed: {str(exc)}"}), 400

        frames, _ = split_frames(samples, frame_size)
        received_session.update({
            "has_file": True,
            "wav_path": recv_path,
            "filename": os.path.basename(up_file.filename),
            "sender_name": "Manual File Upload",
            "received_at": datetime.now().strftime("%H:%M:%S"),
            "duration_s": round(meta.duration_s, 2),
            "frame_size": frame_size,
            "band_low": band_low,
            "band_high": band_high,
            "n_bits": n_bits,
            "repetitions": repetitions,
            "frames": frames,
        })
    else:
        data = request.json or {}
        key = str(data.get("key", "")).strip()
        frame_size = int(data.get("frame_size", received_session["frame_size"]))
        band_low = int(data.get("band_low", received_session["band_low"]))
        band_high = int(data.get("band_high", received_session["band_high"]))
        n_bits = int(data.get("n_bits", received_session["n_bits"]))
        repetitions = int(data.get("repetitions", received_session.get("repetitions", 1)))
        conf_thresh = float(data.get("confidence_threshold", 0.0))
        reference_payload = str(data.get("reference_payload", "")).strip()
        compute_engine = str(data.get("compute_engine", "python")).strip().lower()
        esp32_port = str(data.get("esp32_port", "")).strip()

        if not received_session["has_file"] or not received_session["wav_path"]:
            return jsonify({
                "error": "No received watermarked WAV yet. Send one from PC #1 or upload a WAV."
            }), 400

        samples, _, _ = load_wav(received_session["wav_path"], expected_sr=44100, expected_channels=1)
        frames, _ = split_frames(samples, frame_size)
        received_session["frames"] = frames
        received_session["frame_size"] = frame_size
        received_session["band_low"] = band_low
        received_session["band_high"] = band_high
        received_session["n_bits"] = n_bits
        received_session["repetitions"] = repetitions

    if not key:
        return jsonify({"error": "Enter the Shared Key to decode."}), 400

    total_extract_bits = n_bits * repetitions
    if len(frames) < total_extract_bits:
        return jsonify({
            "error": (
                f"Audio has only {len(frames)} frames; need at least "
                f"{total_extract_bits} ({n_bits} bits x {repetitions})."
            )
        }), 400

    if compute_engine not in ("python", "esp32"):
        return jsonify({"error": f"Unsupported compute_engine: {compute_engine}"}), 400

    try:
        pairs = generate_pairs(key, total_extract_bits, frame_size, band_low, band_high)
    except KeySequenceError as exc:
        return jsonify({"error": str(exc)}), 400

    hw_stats = None
    if compute_engine == "esp32":
        try:
            port = _resolve_esp32_port(esp32_port)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        try:
            raw_extract_rep, extract_hw = _with_esp32_port(
                port,
                lambda esp: esp.extract_payload(
                    frames, pairs, total_extract_bits, confidence_threshold=conf_thresh
                ),
            )
        except (ESP32ProtocolError, OSError, ValueError) as exc:
            return jsonify({"error": f"ESP32 hardware error ({port}): {exc}"}), 502

        hw_stats = {
            "engine": "esp32",
            "port": extract_hw["port"],
            "cpu_mhz": extract_hw["cpu_mhz"],
            "mac": extract_hw["mac"],
            "free_heap": extract_hw["free_heap"],
            "mean_proc_ms": extract_hw["mean_proc_ms"],
            "total_proc_ms": extract_hw["total_proc_ms"],
        }
    else:
        raw_extract_rep = extract_payload(
            frames, pairs, total_extract_bits, confidence_threshold=conf_thresh
        )

    extract_rep = decode_repeated_report(raw_extract_rep, n_bits, repetitions)
    received_session["pairs"] = pairs
    received_session["extract_report"] = extract_rep
    received_session["raw_extract_report"] = raw_extract_rep

    ref_bits = None
    eval_ber = None
    eval_nc = None
    if reference_payload:
        ref_bits, err = _validate_binary_payload(reference_payload)
        if err:
            return jsonify({"error": f"Reference payload error: {err}"}), 400
        assert ref_bits is not None
        if len(ref_bits) != n_bits:
            return jsonify({
                "error": f"Reference payload length ({len(ref_bits)}) does not match n_bits ({n_bits})."
            }), 400
        erasure_mask = [br.is_erasure for br in extract_rep.bit_results]
        eval_ber = round(float(ber(ref_bits, extract_rep.payload, erasure_mask=erasure_mask)), 4)
        eval_nc = round(float(normalized_correlation(ref_bits, extract_rep.payload)), 4)

    mean_conf = float(np.mean([br.confidence for br in extract_rep.bit_results])) if extract_rep.bit_results else 0.0

    bit_cards = []
    for i, br in enumerate(extract_rep.bit_results):
        matched = None
        if ref_bits is not None:
            matched = bool(ref_bits[i] == br.bit and not br.is_erasure)
        bit_cards.append({
            "index": i,
            "extracted_bit": br.bit,
            "confidence": round(float(br.confidence), 5),
            "is_erasure": bool(br.is_erasure),
            "pair": list(pairs[i]),
            "matched": matched,
        })

    return jsonify({
        "status": "decoded",
        "filename": received_session["filename"],
        "sender_name": received_session["sender_name"],
        "received_at": received_session["received_at"],
        "duration_s": received_session["duration_s"],
        "n_bits": n_bits,
        "n_erasures": extract_rep.n_erasures,
        "extracted_payload": extract_rep.payload_str(),
        "mean_confidence": round(mean_conf, 5),
        "eval_ber": eval_ber,
        "eval_nc": eval_nc,
        "repetitions": repetitions,
        "compute_engine": compute_engine,
        "hw_stats": hw_stats,
        "has_ref_bits": bool(received_session.get("has_ref_bits")),
        "ref_orig_n_bits": len(received_session.get("ref_payload", "")),
        "ref_encoded_n_bits": len(received_session.get("ref_encoded_bits", "")),
        "flip_summary": _summarize_flip_metrics(ref_bits, raw_extract_rep, extract_rep, repetitions),
        "bit_cards": bit_cards,
    })


@app.route("/api/verify-received", methods=["POST"])
def verify_received_against_ref():
    """Post-decode check comparing blindly extracted bits against separately transmitted ESP-NOW encoded bits."""
    extract_rep = received_session.get("extract_report")
    raw_extract_rep = received_session.get("raw_extract_report")
    if extract_rep is None or raw_extract_rep is None:
        return jsonify({"error": "Run Blindly Extract first before verifying."}), 400

    data = request.json or {}
    ref_payload_str = str(data.get("reference_payload") or received_session.get("ref_payload") or "").strip()
    ref_enc_str = str(data.get("reference_encoded_bits") or received_session.get("ref_encoded_bits") or "").strip()
    if not ref_payload_str:
        return jsonify({
            "error": "No separate reference bits received via ESP-NOW (or enter Reference ID manually)."
        }), 400

    ref_bits, err = _validate_binary_payload(ref_payload_str)
    if err or ref_bits is None:
        return jsonify({"error": err or "Invalid reference payload"}), 400
    n_bits = len(extract_rep.payload)
    if len(ref_bits) != n_bits:
        return jsonify({
            "error": f"Reference length ({len(ref_bits)}) does not match extracted length ({n_bits})."
        }), 400

    reps = int(received_session.get("repetitions", 1))
    erasure_mask = [br.is_erasure for br in extract_rep.bit_results]
    eval_ber = round(float(ber(ref_bits, extract_rep.payload, erasure_mask=erasure_mask)), 4)
    eval_nc = round(float(normalized_correlation(ref_bits, extract_rep.payload)), 4)
    flip_summary = _summarize_flip_metrics(ref_bits, raw_extract_rep, extract_rep, reps)
    bit_matched = [
        bool(ref_bits[i] == br.bit and not br.is_erasure)
        for i, br in enumerate(extract_rep.bit_results)
    ]

    raw_ext_str = raw_extract_rep.payload_str()
    enc_total = len(ref_enc_str) if ref_enc_str else len(raw_ext_str)
    enc_matches = None
    enc_ber = None
    if ref_enc_str and len(ref_enc_str) == len(raw_ext_str):
        enc_matches = sum(1 for a, b in zip(ref_enc_str, raw_ext_str) if a == b)
        enc_ber = round(float((enc_total - enc_matches) / max(1, enc_total)), 4)

    return jsonify({
        "status": "verified",
        "verified_match": bool(eval_ber == 0.0),
        "eval_ber": eval_ber,
        "eval_nc": eval_nc,
        "extracted_payload": extract_rep.payload_str(),
        "ref_payload": ref_payload_str,
        "raw_extracted_bits": raw_ext_str,
        "ref_encoded_bits": ref_enc_str,
        "encoded_matches": enc_matches,
        "encoded_total": enc_total,
        "encoded_ber": enc_ber,
        "bit_matched": bit_matched,
        "flip_summary": flip_summary,
    })


@app.route("/api/decoder-frame-details/<int:idx>", methods=["GET"])
def get_decoder_frame_details(idx: int):
    """Return blind DCT spectrum and pair info for a received frame (no original audio)."""
    if not received_session["frames"] or idx < 0 or idx >= len(received_session["frames"]):
        return jsonify({"error": "Invalid or unavailable received frame index."}), 400

    pair = received_session["pairs"][idx] if idx < len(received_session["pairs"]) else None
    ext_res = (
        received_session["extract_report"].bit_results[idx]
        if received_session["extract_report"]
        and idx < len(received_session["extract_report"].bit_results)
        else None
    )

    return jsonify(
        _build_frame_spectrum_payload(
            idx=idx,
            orig_frame=None,
            wm_frame=received_session["frames"][idx],
            pair=pair,
            frame_size=received_session["frame_size"],
            band_low=received_session["band_low"],
            band_high=received_session["band_high"],
            target_bit=None,
            emb_res=None,
            ext_res=ext_res,
        )
    )


@app.route("/audio/<which>", methods=["GET"])
def stream_audio(which: str):
    """Serve audio files for browser HTML5 playback."""
    mapping = {
        "original": os.path.join(OUTPUT_DIR, "dashboard_original.wav"),
        "watermarked": os.path.join(OUTPUT_DIR, "dashboard_watermarked.wav"),
        "attacked": os.path.join(OUTPUT_DIR, "dashboard_attacked.wav"),
        "received": os.path.join(OUTPUT_DIR, "received_watermarked.wav"),
    }
    path = mapping.get(which)
    if not path or not os.path.exists(path):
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
    coeffs = dct2(samples)

    key = active_session.get("key", "secret-demo-key-2026")
    band_high = int(active_session.get("band_high", 256))
    pairs = generate_pairs(key, 32, 2048, 8, band_high)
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


@app.route("/api/esp32/ports", methods=["GET"])
def get_esp32_ports():
    """List USB/serial ports available for ESP32 hardware coprocessing."""
    ports = list_serial_ports()
    default_port = ports[0]["device"] if ports else ""
    return jsonify({"ports": ports, "default_port": default_port})


@app.route("/api/esp32/ping", methods=["POST"])
def ping_esp32():
    """Ping the connected ESP32 hardware node and return chip capabilities."""
    data = request.json or {}
    requested_port = str(data.get("port", "")).strip()
    try:
        port = _resolve_esp32_port(requested_port)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        info = _with_esp32_port(port, lambda esp: esp.ping())
        return jsonify(info)
    except (ESP32ProtocolError, OSError, ValueError) as exc:
        return jsonify({"error": f"Failed to reach ESP32 on {port}: {exc}"}), 502


@app.route("/api/esp32/discover", methods=["POST"])
def discover_esp32_peers():
    """Broadcast ESP-NOW scan request from local ESP32 to find listening receiver peers."""
    data = request.json or {}
    requested_port = str(data.get("port", "")).strip()
    scan_ms = int(data.get("scan_ms", 400))
    try:
        port = _resolve_esp32_port(requested_port)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        peers = _with_esp32_port(port, lambda esp: esp.discover_peers(scan_ms=scan_ms))
        return jsonify({"port": port, "peers": peers})
    except (ESP32ProtocolError, OSError, ValueError) as exc:
        return jsonify({"error": f"ESP32 peer scan failed on {port}: {exc}"}), 502


@app.route("/api/esp32/rx/start", methods=["POST"])
def start_esp32_rx():
    """Put Receiver ESP32 into continuous ESP-NOW wireless listening mode."""
    data = request.json or {}
    requested_port = str(data.get("port", "")).strip()
    try:
        port = _resolve_esp32_port(requested_port)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    _stop_esp32_rx_listener()
    try:
        esp = ESP32Watermarker(port)
        rx_info = esp.set_rx_mode(True)
    except (ESP32ProtocolError, OSError, ValueError) as exc:
        return jsonify({"error": f"Failed to start ESP-NOW listener on {port}: {exc}"}), 502

    stop_ev = threading.Event()
    thr = threading.Thread(
        target=_esp32_rx_poll_loop,
        args=(port, stop_ev),
        daemon=True,
        name=f"esp32-rx-{port}",
    )
    with _esp32_lock:
        _esp32_rx.update({
            "running": True,
            "port": port,
            "esp": esp,
            "thread": thr,
            "mac": rx_info["mac"],
            "stop_event": stop_ev,
            "frames_rx": 0,
            "total_frames": 0,
            "last_rssi": None,
            "last_session_id": None,
            "last_error": None,
        })
    thr.start()

    return jsonify({
        "status": "listening",
        "port": port,
        "mac": rx_info["mac"],
    })


@app.route("/api/esp32/rx/stop", methods=["POST"])
def stop_esp32_rx():
    """Stop the active Receiver ESP32 wireless listener and release its COM port."""
    _stop_esp32_rx_listener()
    return jsonify({"status": "stopped"})


@app.route("/api/esp32/rx/status", methods=["GET"])
def get_esp32_rx_status():
    """Return status and live frame progress of the Receiver ESP32 wireless listener."""
    with _esp32_lock:
        return jsonify({
            "running": bool(_esp32_rx["running"]),
            "port": _esp32_rx["port"],
            "mac": _esp32_rx["mac"],
            "frames_rx": int(_esp32_rx["frames_rx"]),
            "total_frames": int(_esp32_rx["total_frames"]),
            "last_rssi": _esp32_rx["last_rssi"],
            "last_session_id": _esp32_rx["last_session_id"],
            "last_error": _esp32_rx["last_error"],
            "event_counter": int(received_session["event_counter"]),
        })


@app.route("/api/esp32/wireless-send", methods=["POST"])
def wireless_send_existing():
    """
    Send the currently watermarked (or attacked) WAV from PC #1 -> ESP32 #1 -> ESP-NOW -> ESP32 #2.
    """
    data = request.json or {}
    requested_port = str(data.get("port", data.get("esp32_port", ""))).strip()
    peer_mac = str(data.get("peer_mac", "")).strip()
    use_attacked = bool(data.get("use_attacked", False))

    try:
        port = _resolve_esp32_port(requested_port)
        if not peer_mac:
            raise ValueError("Receiver ESP32 Peer MAC address is required.")
        parse_mac_address(peer_mac)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    wav_path = os.path.join(
        OUTPUT_DIR,
        "dashboard_attacked.wav" if use_attacked else "dashboard_watermarked.wav",
    )
    if not os.path.exists(wav_path):
        return jsonify({"error": "No watermarked audio ready. Run 'Embed & Extract' first."}), 400

    try:
        samples, _, _ = load_wav(wav_path, expected_sr=44100, expected_channels=1)
        frame_size = int(data.get("frame_size", active_session.get("frame_size", 2048)))
        frames, _ = split_frames(samples, frame_size)
    except (AudioFormatError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    sid = (int(time.time() * 100) % 65000) + 1
    total_frames = len(frames)
    tx_payload_str = str(active_session.get("payload_str", "")).strip()
    tx_band_high = int(active_session.get("band_high", 256))
    tx_reps = int(active_session.get("repetitions", 1))
    tx_encoded_bits = (
        repeat_payload([int(b) for b in tx_payload_str], tx_reps) if tx_payload_str else []
    )

    def _tx_all(esp):
        ping_info = esp.ping()
        ref_rf_ms = 0.0
        if tx_encoded_bits:
            ref_st = esp.wireless_send_ref_bits(peer_mac, sid, len(tx_payload_str), tx_encoded_bits)
            ref_rf_ms = round(ref_st["rf_us"] / 1000.0, 2)
        t_rf_us = 0
        t_retries = 0
        t_pkts = 0
        for idx, frame in enumerate(frames):
            _, _, st = esp.wireless_send_frame(
                peer_mac=peer_mac,
                session_id=sid,
                frame_idx=idx,
                total_frames=total_frames,
                frame=frame,
                embed=False,
                echo_pcm=False,
                band_high=tx_band_high,
                repetitions=tx_reps,
            )
            t_rf_us += st["rf_us"]
            t_retries += st["retries"]
            t_pkts += st["packets_sent"]
        return ping_info, t_rf_us, t_retries, t_pkts, ref_rf_ms

    try:
        ping_info, rf_us, retries, pkts, ref_rf_ms = _with_esp32_port(port, _tx_all)
    except (ESP32ProtocolError, OSError, ValueError) as exc:
        return jsonify({"error": f"ESP-NOW wireless send failed ({port}): {exc}"}), 502

    return jsonify({
        "status": "sent",
        "transport": "espnow",
        "port": port,
        "src_mac": ping_info["mac"],
        "peer_mac": peer_mac.lower(),
        "session_id": sid,
        "frames_sent": total_frames,
        "packets_sent": pkts,
        "retries": retries,
        "rf_total_ms": round(rf_us / 1000.0, 2),
        "rf_ms_per_frame": round((rf_us / max(1, total_frames)) / 1000.0, 2),
        "ref_bits_sent": bool(tx_encoded_bits),
        "ref_orig_n_bits": len(tx_payload_str),
        "ref_encoded_n_bits": len(tx_encoded_bits),
        "ref_rf_ms": ref_rf_ms,
        "band_low": active_session.get("band_low", 8),
        "band_high": tx_band_high,
        "repetitions": tx_reps,
        "n_bits": len(tx_payload_str) or 32,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DCT Blind Audio Watermarking Dashboard")
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind host (0.0.0.0 allows Wi-Fi peer connections; 127.0.0.1 is local only)",
    )
    parser.add_argument("--port", type=int, default=5000, help="HTTP port (default: 5000)")
    cli_args = parser.parse_args()

    lan_ip = get_lan_ip()
    print("\n" + "=" * 64)
    print("Audio Watermarking Workbench & 2-PC Wi-Fi Server")
    print(f"  Local browser (use for mic & local control): http://127.0.0.1:{cli_args.port}")
    if cli_args.host == "0.0.0.0":
        print(f"  Wi-Fi Receiver URL (paste into PC #1):       http://{lan_ip}:{cli_args.port}")
    print("=" * 64 + "\n")
    socketio.run(
        app,
        host=cli_args.host,
        port=cli_args.port,
        debug=False,
        allow_unsafe_werkzeug=True,
    )
