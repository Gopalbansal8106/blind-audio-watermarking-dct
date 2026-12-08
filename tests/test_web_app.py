"""
Tests for Flask web_app/app.py endpoints, including 2-PC Wi-Fi transfer and blind decode.
"""
import io
import os
import sys

import numpy as np
import pytest
import soundfile as sf

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from audio_watermarking.audio_io import save_wav
from web_app import app as web_module


@pytest.fixture
def isolated_client(tmp_path, monkeypatch):
    """Provide a Flask test client with isolated input/output folders and fresh session state."""
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    in_dir.mkdir()
    out_dir.mkdir()

    monkeypatch.setattr(web_module, "INPUT_DIR", str(in_dir))
    monkeypatch.setattr(web_module, "OUTPUT_DIR", str(out_dir))

    # Create a broadband test audio clip
    rng = np.random.default_rng(77)
    samples = (rng.standard_normal(44100 * 3) * 0.25).astype(np.float64)
    save_wav(str(in_dir / "sample.wav"), samples, 44100)

    # Reset received session
    web_module.received_session.update({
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
        "event_counter": 0,
        "paired_sender_name": None,
        "paired_at": None,
        "pair_counter": 0,
    })

    return web_module.app.test_client(), in_dir, out_dir


def test_basic_pages_and_network_info(isolated_client):
    client, _, _ = isolated_client
    assert client.get("/").status_code == 200
    net = client.get("/api/network-info")
    assert net.status_code == 200
    assert "receiver_url" in net.get_json()
    presets = client.get("/api/presets").get_json()["presets"]
    assert "sample.wav" in presets


def test_process_rejects_invalid_payload(isolated_client):
    client, _, _ = isolated_client
    res = client.post("/api/process", json={"filename": "sample.wav", "payload": "1012abc"})
    assert res.status_code == 400
    assert "binary" in res.get_json()["error"].lower()


def test_process_attack_and_2pc_wifi_blind_decode(isolated_client, monkeypatch):
    client, _, _ = isolated_client
    payload = "10110010011010011100101000110101"
    shared_key = "wifi-demo-secret-key"

    # 1. PC #1 embeds watermark
    res = client.post("/api/process", json={
        "filename": "sample.wav",
        "payload": payload,
        "key": shared_key,
        "delta": 0.12,
        "distortion_limit": 50.0,
    })
    assert res.status_code == 200
    proc = res.get_json()
    assert proc["ber"] == 0.0
    assert proc["extracted_payload"] == payload

    # Inspect encoder frame
    f_res = client.get("/api/frame-details/1")
    assert f_res.status_code == 200
    assert f_res.get_json()["pair"]["orig_a_mag"] is not None

    # Attack simulation
    atk = client.post("/api/attack", json={"type": "gain", "gain_db": -3.0})
    assert atk.status_code == 200
    assert atk.get_json()["ber"] == 0.0

    # 2. PC #1 sends ONLY watermarked WAV over HTTP to PC #2 (mocking network transport)
    captured = {}

    class DummyResp:
        status_code = 200

        def __init__(self, body):
            self._body = body

        def json(self):
            return self._body

    def fake_post(url, files=None, data=None, timeout=15):
        captured["url"] = url
        captured["form_data"] = dict(data)
        _, file_obj, _ = files["file"]
        wav_bytes = file_obj.read()
        captured["wav_bytes"] = wav_bytes

        # Assert privacy: key and payload must NEVER be transmitted over Wi-Fi
        assert shared_key not in str(data)
        assert payload not in str(data)

        # Deliver directly into PC #2's /api/receive-watermarked endpoint
        recv_res = client.post(
            "/api/receive-watermarked",
            data={
                **data,
                "file": (io.BytesIO(wav_bytes), "watermarked_transfer.wav"),
            },
            content_type="multipart/form-data",
        )
        return DummyResp(recv_res.get_json())

    monkeypatch.setattr(web_module.requests, "post", fake_post)

    send_res = client.post("/api/send-to-peer", json={"peer_url": "http://192.168.1.50:5000"})
    assert send_res.status_code == 200
    assert captured["url"] == "http://192.168.1.50:5000/api/receive-watermarked"

    # 3. PC #2 polls received-latest and blindly decodes without reference payload
    latest = client.get("/api/received-latest").get_json()
    assert latest["has_file"] is True

    blind_res = client.post("/api/blind-decode", json={"key": shared_key})
    assert blind_res.status_code == 200
    blind_data = blind_res.get_json()
    assert blind_data["extracted_payload"] == payload
    assert blind_data["eval_ber"] is None  # no reference payload supplied

    # Blind frame details must NOT expose original spectrum
    dec_frame = client.get("/api/decoder-frame-details/1").get_json()
    assert dec_frame["dct_orig"] is None
    assert dec_frame["pair"]["orig_a_mag"] is None

    # Wrong key on PC #2 must fail to match
    wrong_res = client.post("/api/blind-decode", json={
        "key": "wrong-key-1234",
        "reference_payload": payload,
    }).get_json()
    assert wrong_res["eval_ber"] > 0.2


def test_upload_with_silence_trim(isolated_client):
    client, _, _ = isolated_client
    sr = 44100
    # 1s silence + 2.5s active broadband signal
    silence = np.zeros(sr, dtype=np.float64)
    rng = np.random.default_rng(5)
    active = rng.standard_normal(int(sr * 2.5)) * 0.2
    combined = np.concatenate([silence, active])

    buf = io.BytesIO()
    sf.write(buf, combined, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)

    res = client.post(
        "/api/upload",
        data={"file": (buf, "mic_test.wav"), "trim_silence": "true"},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["trimmed_silence"] is True
    # Trimmed duration should be ~2.5s (less than original 3.5s)
    assert 2.0 <= data["duration_s"] < 3.0


def test_connect_peer_handshake_and_fresh_clone_presets(isolated_client, monkeypatch):
    client, in_dir, _ = isolated_client

    # Simulate fresh clone with empty data/input/ -> auto-generates test_tone.wav
    for f in in_dir.iterdir():
        f.unlink()
    presets = client.get("/api/presets").get_json()["presets"]
    assert "test_tone.wav" in presets

    class DummyResp:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body

        def json(self):
            return self._body

    def fake_get(url, timeout=5):
        assert url.endswith("/api/ping")
        r = client.get("/api/ping")
        return DummyResp(r.status_code, r.get_json())

    def fake_post(url, json=None, timeout=5):
        assert url.endswith("/api/pair")
        r = client.post("/api/pair", json=json)
        return DummyResp(r.status_code, r.get_json())

    monkeypatch.setattr(web_module.requests, "get", fake_get)
    monkeypatch.setattr(web_module.requests, "post", fake_post)

    conn = client.post("/api/connect-peer", json={"peer_url": "http://192.168.1.44:5000"})
    assert conn.status_code == 200
    conn_data = conn.get_json()
    assert conn_data["status"] == "connected"

    latest = client.get("/api/received-latest").get_json()
    assert latest["paired_sender_name"] is not None
    assert latest["pair_counter"] == 1


def test_process_with_3x_repetition_and_short_clip_guard(isolated_client):
    client, in_dir, _ = isolated_client
    payload = "10110010011010011100101000110101"

    # 3s sample.wav has ~64 frames -> 3x repetition (needs 96 frames) must return clear 400
    res_short = client.post("/api/process", json={
        "filename": "sample.wav",
        "payload": payload,
        "repetitions": 3,
        "band_high": 256,
    })
    assert res_short.status_code == 400
    assert "96 frames" in res_short.get_json()["error"]

    # Create a 5s clip (~107 frames) -> 3x repetition succeeds with BER=0.0
    rng = np.random.default_rng(19)
    long_sig = (rng.standard_normal(44100 * 5) * 0.15).astype(np.float64)
    save_wav(str(in_dir / "long_clip.wav"), long_sig, 44100)

    res_ok = client.post("/api/process", json={
        "filename": "long_clip.wav",
        "payload": payload,
        "key": "rep-key-2026",
        "delta": 0.15,
        "band_high": 256,
        "repetitions": 3,
    })
    assert res_ok.status_code == 200
    data = res_ok.get_json()
    assert data["repetitions"] == 3
    assert data["total_embed_bits"] == 96
    assert data["ber"] == 0.0
    assert data["extracted_payload"] == payload


def test_auto_band_selects_low_mid_on_bandlimited_speech(isolated_client):
    """When upper frequencies [128..512) lack energy, Auto must pick band [8..128) and get BER=0."""
    from audio_watermarking.transforms import idct2

    client, in_dir, _ = isolated_client
    rng = np.random.default_rng(404)
    n_frames = 80
    frames = []
    for _ in range(n_frames):
        c = np.zeros(2048, dtype=np.float64)
        # Put energy strictly in [8, 128) so higher bands fail/skip
        c[8:128] = rng.standard_normal(120) * 0.4
        frames.append(idct2(c))
    sig = np.concatenate(frames)
    sig = sig / (np.max(np.abs(sig)) + 1e-9) * 0.6
    save_wav(str(in_dir / "lowband_voice.wav"), sig, 44100)

    payload = "10110010011010011100101000110101"
    res = client.post("/api/process", json={
        "filename": "lowband_voice.wav",
        "payload": payload,
        "key": "auto-band-test-key",
        "delta": 0.1,
        "band_high": "auto",
        "repetitions": "auto",
    })
    assert res.status_code == 200
    data = res.get_json()
    assert data["band_high"] == 128
    assert data["auto_band"] is True
    assert data["ber"] == 0.0
    assert data["extracted_payload"] == payload


def test_auto_mode_prefers_3x_majority_vote_on_long_clip_for_noise_resilience(isolated_client):
    """Clips >= 4.5s should automatically receive 3x coding and [8..128] so AWGN 30dB gets BER=0."""
    client, in_dir, _ = isolated_client
    rng = np.random.default_rng(707)
    long_sig = (rng.standard_normal(44100 * 6) * 0.2).astype(np.float64)
    save_wav(str(in_dir / "long_song.wav"), long_sig, 44100)

    payload = "10110010011010011100101000110101"
    res = client.post("/api/process", json={
        "filename": "long_song.wav",
        "payload": payload,
        "key": "auto-robust-key",
        "delta": 0.1,
        "band_high": "auto",
        "repetitions": "auto",
    })
    assert res.status_code == 200
    data = res.get_json()
    assert data["band_high"] == 128
    assert data["repetitions"] == 3
    assert data["ber"] == 0.0

    atk = client.post("/api/attack", json={"type": "awgn", "snr_db": 30.0})
    assert atk.status_code == 200
    atk_data = atk.get_json()
    assert atk_data["ber"] == 0.0
    assert atk_data["flip_summary"]["has_reference"] is True
    assert atk_data["flip_summary"]["final_flips"] == 0

    sweep = client.post("/api/attack-matrix")
    assert sweep.status_code == 200
    sweep_data = sweep.get_json()
    assert len(sweep_data["rows"]) == 7
    assert sweep_data["rows"][0]["label"] == "Clean Baseline"
    assert sweep_data["rows"][0]["ber"] == 0.0



