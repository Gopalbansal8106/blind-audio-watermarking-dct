"""
Tests for ESP32 serial protocol bridge (src/audio_watermarking/esp32_bridge.py)
and Flask ESP32 compute_engine / USB routes (web_app/app.py), using an
in-memory serial simulator so tests run reliably without attached hardware.
"""
import io
import os
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from audio_watermarking.audio_io import save_wav
from audio_watermarking.embedder import embed_bit_in_frame
from audio_watermarking.esp32_bridge import (
    SYNC_BYTES,
    ESP32ProtocolError,
    ESP32Watermarker,
    crc16_ccitt,
    list_serial_ports,
)
from audio_watermarking.extractor import extract_bit_from_frame
from audio_watermarking.transforms import dct2, idct2
from web_app import app as web_module


class _FakeSerialPort:
    """In-memory serial stream emulating ESP32 watermark_dsp_node.ino responses."""

    def __init__(self, corrupt_crc: bool = False):
        self.baudrate = 921600
        self.timeout = 2.5
        self.write_timeout = 2.5
        self.dtr = False
        self.rts = False
        self.is_open = False
        self.corrupt_crc = corrupt_crc
        self._rx = bytearray()
        self._tx = bytearray()
        self._rx_enabled = False
        self._rx_queue = []
        self._rx_ref_box = []
        self._shared_bus = None
        self._shared_ref_box = None

    def open(self) -> None:
        self.is_open = True

    def close(self) -> None:
        self.is_open = False

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def reset_output_buffer(self) -> None:
        self._tx.clear()

    def flush(self) -> None:
        pass

    def read(self, size: int = 1) -> bytes:
        if not self._rx:
            return b""
        chunk = bytes(self._rx[:size])
        del self._rx[:size]
        return chunk

    def _enqueue_packet(self, cmd: str, payload: bytes) -> None:
        meta = struct.pack("<cH", cmd.encode("ascii"), len(payload))
        crc = crc16_ccitt(meta + payload)
        if self.corrupt_crc:
            crc ^= 0x0001
        self._rx.extend(SYNC_BYTES + meta + payload + struct.pack("<H", crc))

    def write(self, data: bytes) -> int:
        self._tx.extend(data)
        self._process_tx()
        return len(data)

    def _process_tx(self) -> None:
        while len(self._tx) >= 7:
            idx = self._tx.find(SYNC_BYTES)
            if idx < 0:
                self._tx.clear()
                return
            if idx > 0:
                del self._tx[:idx]
            if len(self._tx) < 5:
                return
            meta = bytes(self._tx[2:5])
            cmd_b, plen = struct.unpack("<cH", meta)
            total_len = 2 + 3 + plen + 2
            if len(self._tx) < total_len:
                return
            payload = bytes(self._tx[5 : 5 + plen])
            rx_crc = struct.unpack("<H", self._tx[5 + plen : total_len])[0]
            del self._tx[:total_len]
            if rx_crc != crc16_ccitt(meta + payload):
                continue

            cmd = cmd_b.decode("ascii")
            if cmd == "P":
                # Simulate realistic ESP32 ROM boot chatter ahead of the sync marker
                self._rx.extend(b"rst:0x1 (POWERON_RESET)\r\n")
                mac_bytes = bytes([0xB0, 0xCB, 0xD8, 0x0A, 0x96, 0xFC])
                reply = struct.pack("<HI", 240, 227184) + mac_bytes + struct.pack("<BH", 1, 4096)
                self._enqueue_packet("p", reply)
            elif cmd == "E":
                i, j, bit, delta, max_dist, n = struct.unpack("<HHBffH", payload[:15])
                pcm = np.frombuffer(payload[15:], dtype="<i2").astype(np.float64) / 32768.0
                coeffs = dct2(pcm)
                new_coeffs, emb_res = embed_bit_in_frame(
                    coeffs, (i, j), bit, delta=delta, max_distortion_limit=max_dist
                )
                out_f = idct2(new_coeffs) if emb_res.embedded else pcm
                out_pcm = np.clip(np.round(out_f * 32767.0), -32768, 32767).astype("<i2")
                status = 0 if emb_res.embedded else 1
                header = struct.pack("<BIfH", status, 12500, float(emb_res.distortion), 0)
                self._enqueue_packet("e", header + out_pcm.tobytes())
            elif cmd == "X":
                i, j, n = struct.unpack("<HHH", payload[:6])
                pcm = np.frombuffer(payload[6:], dtype="<i2").astype(np.float64) / 32768.0
                coeffs = dct2(pcm)
                ext = extract_bit_from_frame(coeffs, (i, j))
                a_mag = float(abs(coeffs[i]))
                b_mag = float(abs(coeffs[j]))
                reply = struct.pack("<BfffI", ext.bit, float(ext.confidence), a_mag, b_mag, 5800)
                self._enqueue_packet("x", reply)
            elif cmd == "D":
                mac_b = bytes([0xB0, 0xCB, 0xD8, 0x09, 0xB2, 0xD0])
                peer_entry = mac_b + struct.pack("<bBH", -41, 1, 15)
                self._enqueue_packet("d", bytes([1]) + peer_entry)
            elif cmd == "R":
                self._rx_enabled = bool(payload[0])
                mac_b = bytes([0xB0, 0xCB, 0xD8, 0x09, 0xB2, 0xD0])
                self._enqueue_packet("r", bytes([1 if self._rx_enabled else 0]) + mac_b + bytes([len(self._rx_queue)]))
            elif cmd == "F":
                if not self._rx_queue:
                    self._enqueue_packet("f", b"\x00\x00")
                else:
                    item = self._rx_queue.pop(0)
                    sid, fidx, tot, rssi, n, meta_b, pcm_bytes = item
                    hdr = struct.pack("<BHHHbHB", 1, sid, fidx, tot, rssi, n, meta_b)
                    self._enqueue_packet("f", hdr + pcm_bytes)
            elif cmd == "G":
                if not self._rx_ref_box:
                    self._enqueue_packet("g", b"\x00")
                else:
                    sid, orig_n, enc_n, ref_bytes = self._rx_ref_box.pop(0)
                    hdr = struct.pack("<BHHH", 1, sid, orig_n, enc_n)
                    self._enqueue_packet("g", hdr + ref_bytes)
            elif cmd == "B":
                sid, orig_n, enc_n = struct.unpack("<HHH", payload[6:12])
                ref_bytes = payload[12:]
                if self._shared_ref_box is not None:
                    self._shared_ref_box.append((sid, orig_n, enc_n, ref_bytes))
                self._enqueue_packet("b", struct.pack("<BIB", 0, 1200, 0))
            elif cmd == "W":
                sid, fidx, tot, flags, i, j, bit, delta, max_dist, n = struct.unpack(
                    "<HHHBHHBffH", payload[6:28]
                )
                meta_b = (flags >> 2) & 0x3F
                pcm = np.frombuffer(payload[28:], dtype="<i2").astype(np.float64) / 32768.0
                if flags & 0x01:
                    coeffs = dct2(pcm)
                    new_coeffs, emb_res = embed_bit_in_frame(
                        coeffs, (i, j), bit, delta=delta, max_distortion_limit=max_dist
                    )
                    out_f = idct2(new_coeffs) if emb_res.embedded else pcm
                    dist = float(emb_res.distortion)
                    emb_flag = 1 if emb_res.embedded else 0
                else:
                    out_f = pcm
                    dist = 0.0
                    emb_flag = 0
                out_pcm = np.clip(np.round(out_f * 32767.0), -32768, 32767).astype("<i2")
                if self._shared_bus is not None:
                    self._shared_bus.append((sid, fidx, tot, -42, n, meta_b, out_pcm.tobytes()))
                reply_hdr = struct.pack("<BIIBHfHB", 0, 12500, 19000, 0, 19, dist, 0, emb_flag)
                if flags & 0x02:
                    self._enqueue_packet("w", reply_hdr + out_pcm.tobytes())
                else:
                    self._enqueue_packet("w", reply_hdr)


def test_crc16_ccitt_known_vector():
    assert crc16_ccitt(b"123456789") == 0x29B1


def test_list_serial_ports_filters_bluetooth_and_prioritizes_usb(monkeypatch):
    fake_ports = [
        SimpleNamespace(device="COM3", description="Standard Serial over Bluetooth link", hwid="BTHENUM"),
        SimpleNamespace(device="COM9", description="Communications Port", hwid="ACPI\\PNP0501"),
        SimpleNamespace(device="COM11", description="Silicon Labs CP210x USB to UART Bridge", hwid="USB VID:PID=10C4:EA60"),
    ]
    monkeypatch.setattr("serial.tools.list_ports.comports", lambda: fake_ports)

    ports = list_serial_ports()
    assert [p["device"] for p in ports] == ["COM11", "COM9"]
    assert ports[0]["is_usb"] is True
    assert ports[1]["is_usb"] is False


def test_esp32_watermarker_protocol_roundtrip(monkeypatch):
    fake_ser = _FakeSerialPort()
    monkeypatch.setattr("serial.serial_for_url", lambda url, do_not_open=True: fake_ser)

    rng = np.random.default_rng(123)
    frames = [(rng.standard_normal(2048) * 0.25).astype(np.float64) for _ in range(8)]
    pairs = [(12 + 2 * k, 13 + 2 * k) for k in range(8)]
    bits = [1, 0, 1, 1, 0, 0, 1, 0]

    with ESP32Watermarker("COM11") as esp:
        ping = esp.ping()
        assert ping["cpu_mhz"] == 240
        assert ping["mac"] == "b0:cb:d8:0a:96:fc"
        assert ping["max_n"] == 4096

        wm_frames, emb_rep, emb_hw = esp.embed_payload(frames, pairs, bits, delta=0.1)
        assert emb_rep.n_embedded == 8
        assert emb_rep.n_skipped == 0
        assert emb_hw["mean_proc_ms"] == 12.5

        ext_rep, ext_hw = esp.extract_payload(wm_frames, pairs, len(bits))
        assert ext_rep.payload == bits
        assert ext_hw["mean_proc_ms"] == 5.8


def test_esp32_crc_mismatch_raises(monkeypatch):
    fake_ser = _FakeSerialPort(corrupt_crc=True)
    monkeypatch.setattr("serial.serial_for_url", lambda url, do_not_open=True: fake_ser)

    with ESP32Watermarker("COM11", timeout=0.2) as esp:
        with pytest.raises(ESP32ProtocolError):
            esp.ping(retries=1)


def test_flask_esp32_routes_and_compute_engine(tmp_path, monkeypatch):
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    in_dir.mkdir()
    out_dir.mkdir()

    monkeypatch.setattr(web_module, "INPUT_DIR", str(in_dir))
    monkeypatch.setattr(web_module, "OUTPUT_DIR", str(out_dir))

    rng = np.random.default_rng(55)
    samples = (rng.standard_normal(44100 * 3) * 0.25).astype(np.float64)
    save_wav(str(in_dir / "sample.wav"), samples, 44100)

    fake_ports = [{"device": "COM11", "description": "CP210x USB Bridge", "hwid": "USB", "is_usb": True}]
    monkeypatch.setattr(web_module, "list_serial_ports", lambda: fake_ports)
    monkeypatch.setattr(
        "audio_watermarking.esp32_bridge.serial.serial_for_url",
        lambda url, do_not_open=True: _FakeSerialPort(),
    )

    client = web_module.app.test_client()

    res_ports = client.get("/api/esp32/ports")
    assert res_ports.status_code == 200
    assert res_ports.get_json()["default_port"] == "COM11"

    res_ping = client.post("/api/esp32/ping", json={"port": "COM11"})
    assert res_ping.status_code == 200
    assert res_ping.get_json()["cpu_mhz"] == 240

    payload_str = "10110010101011001110010110011011"
    res_proc = client.post("/api/process", json={
        "filename": "sample.wav",
        "key": "esp-key",
        "payload": payload_str,
        "delta": 0.1,
        "band_high": 256,
        "repetitions": 1,
        "compute_engine": "esp32",
        "esp32_port": "COM11",
    })
    assert res_proc.status_code == 200
    proc_data = res_proc.get_json()
    assert proc_data["compute_engine"] == "esp32"
    assert proc_data["hw_stats"]["port"] == "COM11"
    assert proc_data["ber"] == 0.0
    assert proc_data["extracted_payload"] == payload_str

    wm_path = out_dir / "dashboard_watermarked.wav"
    with open(wm_path, "rb") as f:
        wm_bytes = f.read()

    res_dec = client.post(
        "/api/blind-decode",
        data={
            "file": (io.BytesIO(wm_bytes), "wm.wav"),
            "key": "esp-key",
            "frame_size": "2048",
            "band_low": "8",
            "band_high": "256",
            "repetitions": "1",
            "n_bits": "32",
            "reference_payload": payload_str,
            "compute_engine": "esp32",
            "esp32_port": "COM11",
        },
        content_type="multipart/form-data",
    )
    assert res_dec.status_code == 200
    dec_data = res_dec.get_json()
    assert dec_data["compute_engine"] == "esp32"
    assert dec_data["hw_stats"]["port"] == "COM11"
    assert dec_data["extracted_payload"] == payload_str
    assert dec_data["eval_ber"] == 0.0


def test_espnow_bridge_and_flask_wireless_routes(tmp_path, monkeypatch):
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    in_dir.mkdir()
    out_dir.mkdir()

    monkeypatch.setattr(web_module, "INPUT_DIR", str(in_dir))
    monkeypatch.setattr(web_module, "OUTPUT_DIR", str(out_dir))

    rng = np.random.default_rng(99)
    samples = (rng.standard_normal(44100 * 2) * 0.25).astype(np.float64)
    save_wav(str(in_dir / "sample.wav"), samples, 44100)

    shared_rf_bus = []
    shared_ref_bus = []
    tx_fake = _FakeSerialPort()
    rx_fake = _FakeSerialPort()
    tx_fake._shared_bus = shared_rf_bus
    rx_fake._rx_queue = shared_rf_bus
    tx_fake._shared_ref_box = shared_ref_bus
    rx_fake._rx_ref_box = shared_ref_bus

    fake_ports = [
        {"device": "COM11", "description": "ESP32 TX", "hwid": "USB", "is_usb": True},
        {"device": "COM14", "description": "ESP32 RX", "hwid": "USB", "is_usb": True},
    ]
    monkeypatch.setattr(web_module, "list_serial_ports", lambda: fake_ports)
    monkeypatch.setattr(
        "audio_watermarking.esp32_bridge.serial.serial_for_url",
        lambda url, do_not_open=True: rx_fake if "COM14" in url else tx_fake,
    )

    client = web_module.app.test_client()

    res_disc = client.post("/api/esp32/discover", json={"port": "COM11", "scan_ms": 200})
    assert res_disc.status_code == 200
    peers = res_disc.get_json()["peers"]
    assert peers[0]["mac"] == "b0:cb:d8:09:b2:d0"
    assert peers[0]["rx_ready"] is True

    payload_str = "10110010101011001110010110011011"
    res_proc = client.post("/api/process", json={
        "filename": "sample.wav",
        "key": "espnow-key",
        "payload": payload_str,
        "delta": 0.1,
        "band_high": 256,
        "repetitions": 1,
        "compute_engine": "esp32_espnow",
        "esp32_port": "COM11",
        "peer_mac": "b0:cb:d8:09:b2:d0",
    })
    assert res_proc.status_code == 200
    pj = res_proc.get_json()
    assert pj["hw_stats"]["transport"] == "espnow"
    assert pj["hw_stats"]["peer_mac"] == "b0:cb:d8:09:b2:d0"
    assert pj["ber"] == 0.0
    assert len(shared_rf_bus) == pj["total_frames"]

    # Receiver ESP32 pops wirelessly transferred frames over COM14 and reconstructs WAV
    with ESP32Watermarker("COM14") as rx_esp:
        rx_state = rx_esp.set_rx_mode(True)
        assert rx_state["rx_enabled"] is True
        rx_frames = []
        rx_band = None
        rx_reps = None
        while True:
            pkt = rx_esp.fetch_rx_frame()
            if pkt is None:
                break
            rx_frames.append(pkt["frame"])
            rx_band = pkt["band_high"]
            rx_reps = pkt["repetitions"]
        assert len(rx_frames) == pj["total_frames"]
        assert rx_band == 256
        assert rx_reps == 1
        ref_pkt = rx_esp.fetch_rx_ref_bits()
        assert ref_pkt is not None
        assert ref_pkt["payload_str"] == payload_str
        assert ref_pkt["encoded_str"] == payload_str

    res_send = client.post("/api/esp32/wireless-send", json={
        "port": "COM11",
        "peer_mac": "b0:cb:d8:09:b2:d0",
        "use_attacked": False,
    })
    assert res_send.status_code == 200
    send_json = res_send.get_json()
    assert send_json["status"] == "sent"
    assert send_json["ref_bits_sent"] is True
    assert send_json["ref_orig_n_bits"] == 32

    # Separate verification endpoint check on blind decoded session
    with ESP32Watermarker("COM14") as rx_esp:
        ref_pkt2 = rx_esp.fetch_rx_ref_bits()
        assert ref_pkt2 is not None
        assert ref_pkt2["payload_str"] == payload_str

    wm_path = out_dir / "dashboard_watermarked.wav"
    with open(wm_path, "rb") as f:
        wm_bytes = f.read()
    dec_res = client.post(
        "/api/blind-decode",
        data={
            "file": (io.BytesIO(wm_bytes), "wm.wav"),
            "key": "espnow-key",
            "frame_size": "2048",
            "band_low": "8",
            "band_high": "256",
            "repetitions": "1",
            "n_bits": "32",
        },
        content_type="multipart/form-data",
    )
    assert dec_res.status_code == 200
    assert dec_res.get_json()["extracted_payload"] == payload_str

    ver_res = client.post("/api/verify-received", json={
        "reference_payload": ref_pkt2["payload_str"],
        "reference_encoded_bits": ref_pkt2["encoded_str"],
    })
    assert ver_res.status_code == 200
    ver_json = ver_res.get_json()
    assert ver_json["verified_match"] is True
    assert ver_json["eval_ber"] == 0.0
    assert ver_json["encoded_matches"] == 32
