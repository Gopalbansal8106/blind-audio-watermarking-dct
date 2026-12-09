"""
esp32_bridge.py — Host Python <-> ESP32 USB Serial DSP Coprocessor Bridge.

Talks to esp32/watermark_dsp_node/watermark_dsp_node.ino at 921600 baud using
CRC-16-CCITT framed binary packets. Supports hardware ping, per-frame DCT-II
embedding ('E'), and per-frame blind extraction ('X') on the ESP32 chip.
"""

from __future__ import annotations

import struct
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import serial
import serial.tools.list_ports

from .embedder import EmbedReport, EmbedResult
from .extractor import BitResult, ExtractReport

SYNC_BYTES = b"\xaa\x55"
DEFAULT_BAUD = 921600


def crc16_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    """Compute CRC-16-CCITT (poly 0x1021, init 0xFFFF) matching ESP32 firmware."""
    crc = init
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def parse_mac_address(mac_str: str) -> bytes:
    """Parse 'aa:bb:cc:dd:ee:ff' or 'aa-bb-cc-dd-ee-ff' into 6 raw bytes."""
    cleaned = mac_str.strip().replace("-", ":").replace(" ", "")
    parts = cleaned.split(":")
    if len(parts) != 6:
        raise ValueError(f"Invalid MAC address {mac_str!r}; expected aa:bb:cc:dd:ee:ff.")
    try:
        raw = bytes(int(p, 16) for p in parts)
    except ValueError as exc:
        raise ValueError(f"Invalid MAC address {mac_str!r}: {exc}") from exc
    if any(b < 0 or b > 255 for b in raw):
        raise ValueError(f"Invalid MAC byte in {mac_str!r}.")
    return raw


def format_mac_address(mac_bytes: bytes) -> str:
    """Format 6 MAC bytes into lowercase colon-separated string."""
    return ":".join(f"{b:02x}" for b in mac_bytes[:6])


_BAND_HIGH_TO_CODE = {64: 1, 128: 2, 256: 3, 512: 4, 1024: 5}
_CODE_TO_BAND_HIGH = {v: k for k, v in _BAND_HIGH_TO_CODE.items()}


def _encode_framing_meta(band_high: int, repetitions: int) -> int:
    """Pack public (band_high, repetitions) into 6 bits for RF header."""
    b_code = _BAND_HIGH_TO_CODE.get(int(band_high), 0)
    r_code = int(repetitions) if 1 <= int(repetitions) <= 7 else 0
    return ((r_code & 0x07) << 3) | (b_code & 0x07)


def _decode_framing_meta(meta_byte: int) -> Tuple[Optional[int], Optional[int]]:
    """Decode public (band_high, repetitions) from 6-bit RF header field."""
    b_code = meta_byte & 0x07
    r_code = (meta_byte >> 3) & 0x07
    return _CODE_TO_BAND_HIGH.get(b_code), (r_code if 1 <= r_code <= 7 else None)


def _pack_bits_lsb(bits: List[int]) -> bytes:
    """Pack a list of 0/1 bits into bytes (LSB-first within each byte)."""
    buf = bytearray((len(bits) + 7) // 8)
    for idx, bit in enumerate(bits):
        if int(bit):
            buf[idx >> 3] |= 1 << (idx & 7)
    return bytes(buf)


def _unpack_bits_lsb(raw: bytes, n_bits: int) -> List[int]:
    """Unpack n_bits 0/1 bits from LSB-first packed bytes."""
    return [(raw[idx >> 3] >> (idx & 7)) & 1 for idx in range(n_bits)]


def list_serial_ports(include_bluetooth: bool = False) -> List[Dict[str, str]]:
    """List available serial ports, prioritizing USB-UART bridges (ESP32)."""
    ports = []
    for p in serial.tools.list_ports.comports():
        desc = p.description or ""
        is_bt = "bluetooth" in desc.lower()
        if is_bt and not include_bluetooth:
            continue
        ports.append({
            "device": p.device,
            "description": desc,
            "hwid": p.hwid or "",
            "is_usb": "usb" in (p.hwid or "").lower() or "cp210" in desc.lower() or "ch340" in desc.lower(),
        })
    ports.sort(key=lambda item: (not item["is_usb"], item["device"]))
    return ports


class ESP32ProtocolError(RuntimeError):
    """Raised when communication or CRC verification with the ESP32 fails."""


class ESP32Watermarker:
    """Client for running DCT-II audio watermarking directly on an ESP32 over USB."""

    def __init__(self, port: str, baudrate: int = DEFAULT_BAUD, timeout: float = 2.5):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._ser = serial.serial_for_url(port, do_not_open=True)
        self._ser.baudrate = baudrate
        self._ser.timeout = timeout
        self._ser.write_timeout = timeout
        self._ser.dtr = False
        self._ser.rts = False
        self._ser.open()
        # Give USB-UART bridge a brief settle window and clear any boot noise
        time.sleep(0.15)
        self._ser.reset_input_buffer()
        self._ser.reset_output_buffer()

    def close(self) -> None:
        if self._ser and self._ser.is_open:
            self._ser.close()

    def __enter__(self) -> "ESP32Watermarker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _send_packet(self, cmd: str, payload: bytes = b"") -> None:
        cmd_b = cmd.encode("ascii")
        meta = struct.pack("<cH", cmd_b, len(payload))
        crc = crc16_ccitt(meta + payload)
        packet = SYNC_BYTES + meta + payload + struct.pack("<H", crc)
        self._ser.write(packet)
        self._ser.flush()

    def _recv_packet(self, expected_cmd: str) -> bytes:
        deadline = time.monotonic() + self.timeout
        # Hunt for 0xAA 0x55 sync marker (discards any ROM boot text)
        while time.monotonic() < deadline:
            b0 = self._ser.read(1)
            if not b0:
                continue
            if b0 != b"\xaa":
                continue
            b1 = self._ser.read(1)
            if b1 == b"\x55":
                break
        else:
            raise ESP32ProtocolError(
                f"Timed out waiting for ESP32 sync response on {self.port}."
            )

        meta = self._read_exact(3)
        cmd_byte, plen = struct.unpack("<cH", meta)
        payload = self._read_exact(plen) if plen > 0 else b""
        rx_crc = struct.unpack("<H", self._read_exact(2))[0]

        calc_crc = crc16_ccitt(meta + payload)
        if rx_crc != calc_crc:
            raise ESP32ProtocolError(
                f"CRC mismatch from ESP32 (got 0x{rx_crc:04X}, expected 0x{calc_crc:04X})."
            )

        cmd_char = cmd_byte.decode("ascii", errors="replace")
        if cmd_char != expected_cmd:
            raise ESP32ProtocolError(
                f"Unexpected ESP32 reply command {cmd_char!r}, expected {expected_cmd!r}."
            )
        return payload

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        deadline = time.monotonic() + self.timeout
        while len(buf) < n and time.monotonic() < deadline:
            chunk = self._ser.read(n - len(buf))
            if chunk:
                buf.extend(chunk)
        if len(buf) != n:
            raise ESP32ProtocolError(
                f"Incomplete packet from ESP32: expected {n} bytes, got {len(buf)}."
            )
        return bytes(buf)

    def ping(self, retries: int = 3) -> Dict[str, object]:
        """Ping the ESP32 and return hardware telemetry (CPU MHz, heap, MAC, max N)."""
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                self._ser.reset_input_buffer()
                self._send_packet("P")
                pl = self._recv_packet("p")
                if len(pl) != 15:
                    raise ESP32ProtocolError(f"Unexpected ping payload length {len(pl)}.")
                mhz, heap = struct.unpack("<HI", pl[:6])
                mac = ":".join(f"{b:02x}" for b in pl[6:12])
                fw_ver, max_n = struct.unpack("<BH", pl[12:15])
                return {
                    "status": "ready",
                    "port": self.port,
                    "cpu_mhz": mhz,
                    "free_heap": heap,
                    "mac": mac,
                    "fw_version": fw_ver,
                    "max_n": max_n,
                }
            except Exception as exc:
                last_err = exc
                time.sleep(0.25 * (attempt + 1))
        raise ESP32ProtocolError(f"ESP32 ping failed on {self.port}: {last_err}")

    def embed_frame(
        self,
        frame: np.ndarray,
        pair: Tuple[int, int],
        bit: int,
        delta: float,
        max_distortion_limit: float,
    ) -> Tuple[np.ndarray, EmbedResult, int, int]:
        """Send one float64 frame to ESP32 for DCT-II + bit embedding + IDCT-II."""
        n = len(frame)
        pcm16 = np.clip(np.round(frame * 32767.0), -32768, 32767).astype("<i2")
        header = struct.pack(
            "<HHBffH",
            int(pair[0]),
            int(pair[1]),
            int(bit),
            float(delta),
            float(max_distortion_limit),
            n,
        )
        self._send_packet("E", header + pcm16.tobytes())
        pl = self._recv_packet("e")
        if len(pl) != 11 + 2 * n:
            raise ESP32ProtocolError(f"Unexpected embed reply length {len(pl)}.")

        status, proc_us, distortion, clip_count = struct.unpack("<BIfH", pl[:11])
        if status == 2:
            raise ESP32ProtocolError("ESP32 rejected embed arguments (invalid N or indices).")

        out_pcm = np.frombuffer(pl[11:], dtype="<i2").astype(np.float64) / 32768.0
        embedded = status == 0
        skip_reason = None if embedded else "Skipped by ESP32 (silence or distortion limit)."
        res = EmbedResult(
            bit=bit,
            embedded=embedded,
            skip_reason=skip_reason,
            distortion=float(distortion),
        )
        return out_pcm, res, int(proc_us), int(clip_count)

    def extract_frame(
        self,
        frame: np.ndarray,
        pair: Tuple[int, int],
        frame_idx: int = 0,
        confidence_threshold: float = 0.0,
    ) -> Tuple[BitResult, float, float, int]:
        """Send one float64 frame to ESP32 for blind DCT-II + pairwise comparison."""
        n = len(frame)
        pcm16 = np.clip(np.round(frame * 32767.0), -32768, 32767).astype("<i2")
        header = struct.pack("<HHH", int(pair[0]), int(pair[1]), n)
        for attempt in range(2):
            try:
                self._send_packet("X", header + pcm16.tobytes())
                pl = self._recv_packet("x")
                break
            except ESP32ProtocolError:
                if attempt == 1:
                    raise
                self._ser.reset_input_buffer()
                time.sleep(0.02)
        if len(pl) != 17:
            raise ESP32ProtocolError(f"Unexpected extract reply length {len(pl)}.")

        bit, conf, a_mag, b_mag, proc_us = struct.unpack("<BfffI", pl)
        is_erasure = float(conf) < confidence_threshold
        br = BitResult(
            bit=int(bit),
            confidence=float(conf),
            is_erasure=is_erasure,
            frame_idx=frame_idx,
            pair=pair,
        )
        return br, float(a_mag), float(b_mag), int(proc_us)

    def embed_payload(
        self,
        frames: List[np.ndarray],
        pairs: List[Tuple[int, int]],
        payload_bits: List[int],
        delta: float = 0.1,
        max_distortion_limit: float = 100.0,
    ) -> Tuple[List[np.ndarray], EmbedReport, Dict[str, object]]:
        """Embed full payload frame-by-frame on the connected ESP32 hardware."""
        n_bits = len(payload_bits)
        if len(pairs) != n_bits:
            raise ValueError(f"len(pairs)={len(pairs)} != len(payload_bits)={n_bits}.")
        if n_bits > len(frames):
            raise ValueError(f"Payload requires {n_bits} frames, only {len(frames)} available.")

        ping_info = self.ping()
        watermarked: List[np.ndarray] = []
        frame_results: List[EmbedResult] = []
        n_embedded = 0
        n_skipped = 0
        total_clips = 0
        total_proc_us = 0

        for idx, frame in enumerate(frames):
            if idx < n_bits:
                out_f, res, proc_us, clips = self.embed_frame(
                    frame, pairs[idx], payload_bits[idx], delta, max_distortion_limit
                )
                frame_results.append(res)
                total_proc_us += proc_us
                total_clips += clips
                if res.embedded:
                    n_embedded += 1
                    watermarked.append(out_f)
                else:
                    n_skipped += 1
                    watermarked.append(frame.copy())
            else:
                watermarked.append(frame.copy())

        report = EmbedReport(
            n_bits=n_bits,
            n_embedded=n_embedded,
            n_skipped=n_skipped,
            clip_count=total_clips,
            frame_results=frame_results,
        )
        hw_stats = {
            **ping_info,
            "total_proc_us": total_proc_us,
            "mean_proc_ms": round((total_proc_us / max(1, n_bits)) / 1000.0, 3),
            "total_proc_ms": round(total_proc_us / 1000.0, 2),
        }
        return watermarked, report, hw_stats

    def extract_payload(
        self,
        frames: List[np.ndarray],
        pairs: List[Tuple[int, int]],
        n_bits: int,
        confidence_threshold: float = 0.0,
    ) -> Tuple[ExtractReport, Dict[str, object]]:
        """Blindly extract full payload frame-by-frame on the connected ESP32 hardware."""
        if len(pairs) != n_bits:
            raise ValueError(f"len(pairs)={len(pairs)} != n_bits={n_bits}.")
        if n_bits > len(frames):
            raise ValueError(f"Payload expects {n_bits} bits, only {len(frames)} frames.")

        ping_info = self.ping()
        bit_results: List[BitResult] = []
        payload: List[int] = []
        n_erasures = 0
        total_proc_us = 0

        for idx in range(n_bits):
            br, _, _, proc_us = self.extract_frame(
                frames[idx], pairs[idx], frame_idx=idx, confidence_threshold=confidence_threshold
            )
            bit_results.append(br)
            payload.append(br.bit)
            total_proc_us += proc_us
            if br.is_erasure:
                n_erasures += 1

        report = ExtractReport(
            n_bits=n_bits,
            n_erasures=n_erasures,
            payload=payload,
            bit_results=bit_results,
        )
        hw_stats = {
            **ping_info,
            "total_proc_us": total_proc_us,
            "mean_proc_ms": round((total_proc_us / max(1, n_bits)) / 1000.0, 3),
            "total_proc_ms": round(total_proc_us / 1000.0, 2),
        }
        return report, hw_stats

    def discover_peers(self, scan_ms: int = 400) -> List[Dict[str, object]]:
        """Actively scan for listening ESP32 ESP-NOW peers via RF broadcast."""
        units = max(1, min(25, int(scan_ms // 100) or 1))
        self._send_packet("D", bytes([units]))
        pl = self._recv_packet("d")
        if len(pl) < 1:
            raise ESP32ProtocolError("Empty discover reply from ESP32.")
        count = int(pl[0])
        expected = 1 + count * 10
        if len(pl) != expected:
            raise ESP32ProtocolError(f"Unexpected discover reply length {len(pl)} != {expected}.")

        peers: List[Dict[str, object]] = []
        off = 1
        for _ in range(count):
            mac = format_mac_address(pl[off : off + 6])
            rssi, rx_ready, age_ms = struct.unpack("<bBH", pl[off + 6 : off + 10])
            peers.append({
                "mac": mac,
                "rssi": int(rssi),
                "rx_ready": bool(rx_ready),
                "age_ms": int(age_ms),
            })
            off += 10
        peers.sort(key=lambda item: (not item["rx_ready"], -item["rssi"]))
        return peers

    def set_rx_mode(self, enable: bool = True) -> Dict[str, object]:
        """Enable or disable ESP-NOW wireless frame reception on this ESP32."""
        self._send_packet("R", b"\x01" if enable else b"\x00")
        pl = self._recv_packet("r")
        if len(pl) != 8:
            raise ESP32ProtocolError(f"Unexpected rx_mode reply length {len(pl)}.")
        rx_on = bool(pl[0])
        mac = format_mac_address(pl[1:7])
        queued = int(pl[7])
        return {"rx_enabled": rx_on, "mac": mac, "queued_frames": queued}

    def fetch_rx_frame(self) -> Optional[Dict[str, object]]:
        """Pop the next completed wireless audio frame from ESP32 RX queue, if any."""
        self._send_packet("F")
        pl = self._recv_packet("f")
        if len(pl) < 2:
            raise ESP32ProtocolError(f"Unexpected fetch reply length {len(pl)}.")
        has_frame = bool(pl[0])
        if not has_frame:
            return None
        if len(pl) < 11:
            raise ESP32ProtocolError("Truncated wireless frame header from ESP32.")
        _, sid, fidx, tot_frames, rssi, n, meta_byte = struct.unpack("<BHHHbHB", pl[:11])
        pcm_bytes = pl[11:]
        if len(pcm_bytes) != 2 * n:
            raise ESP32ProtocolError(f"Wireless frame PCM length {len(pcm_bytes)} != {2 * n}.")
        frame = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float64) / 32768.0
        band_high, reps = _decode_framing_meta(meta_byte)
        return {
            "session_id": int(sid),
            "frame_idx": int(fidx),
            "total_frames": int(tot_frames),
            "rssi": int(rssi),
            "n_samples": int(n),
            "band_high": band_high,
            "repetitions": reps,
            "frame": frame,
        }

    def wireless_send_ref_bits(
        self,
        peer_mac: str,
        session_id: int,
        orig_n_bits: int,
        encoded_bits: List[int],
    ) -> Dict[str, object]:
        """Transmit encoded verification bits separately over ESP-NOW RF to peer_mac."""
        mac_bytes = parse_mac_address(peer_mac)
        enc_n = len(encoded_bits)
        if enc_n == 0 or enc_n > 1536:
            raise ValueError(f"encoded_bits length must be 1..1536, got {enc_n}.")
        header = mac_bytes + struct.pack(
            "<HHH",
            int(session_id) & 0xFFFF,
            int(orig_n_bits),
            int(enc_n),
        )
        self._send_packet("B", header + _pack_bits_lsb(encoded_bits))
        pl = self._recv_packet("b")
        if len(pl) != 6:
            raise ESP32ProtocolError(f"Unexpected ref-bits send reply length {len(pl)}.")
        status, rf_us, retries = struct.unpack("<BIB", pl)
        if status == 2:
            raise ESP32ProtocolError("ESP32 rejected ref-bits payload.")
        if status == 3:
            raise ESP32ProtocolError(
                f"ESP-NOW ref-bits ACK timed out for session {session_id} -> {peer_mac}."
            )
        return {
            "status": "ok",
            "rf_us": int(rf_us),
            "retries": int(retries),
            "orig_n_bits": int(orig_n_bits),
            "encoded_n_bits": int(enc_n),
        }

    def fetch_rx_ref_bits(self) -> Optional[Dict[str, object]]:
        """Fetch separately transmitted ESP-NOW encoded reference bits from Receiver ESP32."""
        self._send_packet("G")
        pl = self._recv_packet("g")
        if len(pl) < 1:
            raise ESP32ProtocolError("Empty ref-bits fetch reply from ESP32.")
        if not bool(pl[0]):
            return None
        if len(pl) < 7:
            raise ESP32ProtocolError(f"Truncated ref-bits fetch reply ({len(pl)} bytes).")
        sid, orig_n, enc_n = struct.unpack("<HHH", pl[1:7])
        expected_bytes = (enc_n + 7) // 8
        raw_bits = pl[7:]
        if len(raw_bits) != expected_bytes:
            raise ESP32ProtocolError(
                f"Ref-bits length mismatch: got {len(raw_bits)} bytes, expected {expected_bytes}."
            )
        enc_bits = _unpack_bits_lsb(raw_bits, enc_n)
        enc_str = "".join(str(b) for b in enc_bits)
        return {
            "session_id": int(sid),
            "orig_n_bits": int(orig_n),
            "encoded_n_bits": int(enc_n),
            "encoded_bits": enc_bits,
            "encoded_str": enc_str,
            "payload_str": enc_str[:orig_n],
        }

    def wireless_send_frame(
        self,
        peer_mac: str,
        session_id: int,
        frame_idx: int,
        total_frames: int,
        frame: np.ndarray,
        embed: bool = False,
        echo_pcm: bool = False,
        pair: Tuple[int, int] = (0, 0),
        bit: int = 0,
        delta: float = 0.1,
        max_distortion_limit: float = 100.0,
        band_high: int = 0,
        repetitions: int = 0,
    ) -> Tuple[Optional[np.ndarray], Optional[EmbedResult], Dict[str, object]]:
        """Optionally embed one frame on ESP32 and reliably transmit via ESP-NOW RF."""
        mac_bytes = parse_mac_address(peer_mac)
        n = len(frame)
        pcm16 = np.clip(np.round(frame * 32767.0), -32768, 32767).astype("<i2")
        meta = _encode_framing_meta(band_high, repetitions)
        flags = (0x01 if embed else 0) | (0x02 if echo_pcm else 0) | ((meta & 0x3F) << 2)
        header = mac_bytes + struct.pack(
            "<HHHBHHBffH",
            int(session_id) & 0xFFFF,
            int(frame_idx),
            int(total_frames),
            int(flags),
            int(pair[0]),
            int(pair[1]),
            int(bit),
            float(delta),
            float(max_distortion_limit),
            n,
        )
        self._send_packet("W", header + pcm16.tobytes())
        pl = self._recv_packet("w")
        if len(pl) < 19:
            raise ESP32ProtocolError(f"Unexpected wireless_send reply length {len(pl)}.")

        status, dsp_us, rf_us, retries, pkts_sent, distortion, clips, embedded_flag = struct.unpack(
            "<BIIBHfHB", pl[:19]
        )
        if status == 2:
            raise ESP32ProtocolError("ESP32 rejected wireless_send arguments.")
        if status == 3:
            raise ESP32ProtocolError(
                f"ESP-NOW wireless ACK timed out on frame {frame_idx} -> {peer_mac}. "
                "Verify Receiver ESP32 Wireless Listener is active."
            )

        out_pcm: Optional[np.ndarray] = None
        if echo_pcm:
            if len(pl) != 19 + 2 * n:
                raise ESP32ProtocolError(
                    f"Unexpected wireless_send PCM length {len(pl) - 19} != {2 * n}."
                )
            out_pcm = np.frombuffer(pl[19:], dtype="<i2").astype(np.float64) / 32768.0

        emb_res: Optional[EmbedResult] = None
        if embed:
            emb_ok = embedded_flag == 1
            emb_res = EmbedResult(
                bit=bit,
                embedded=emb_ok,
                skip_reason=None if emb_ok else "Skipped by ESP32 (silence or distortion limit).",
                distortion=float(distortion),
            )

        rf_stats = {
            "dsp_us": int(dsp_us),
            "rf_us": int(rf_us),
            "retries": int(retries),
            "packets_sent": int(pkts_sent),
            "clip_count": int(clips),
        }
        return out_pcm, emb_res, rf_stats

    def wireless_embed_and_send_payload(
        self,
        peer_mac: str,
        frames: List[np.ndarray],
        pairs: List[Tuple[int, int]],
        payload_bits: List[int],
        delta: float = 0.1,
        max_distortion_limit: float = 100.0,
        session_id: Optional[int] = None,
        band_high: int = 0,
        repetitions: int = 0,
        orig_n_bits: Optional[int] = None,
    ) -> Tuple[List[np.ndarray], EmbedReport, Dict[str, object]]:
        """Embed watermark on ESP32 #1 and stream all audio frames over ESP-NOW to ESP32 #2."""
        n_bits = len(payload_bits)
        eff_orig_bits = int(orig_n_bits) if orig_n_bits else n_bits
        total_frames = len(frames)
        if len(pairs) != n_bits:
            raise ValueError(f"len(pairs)={len(pairs)} != len(payload_bits)={n_bits}.")
        if n_bits > total_frames:
            raise ValueError(f"Payload requires {n_bits} frames, only {total_frames} available.")

        ping_info = self.ping()
        sid = session_id if session_id is not None else ((int(time.time() * 100) % 65000) + 1)

        ref_stats = self.wireless_send_ref_bits(peer_mac, sid, eff_orig_bits, payload_bits)

        watermarked: List[np.ndarray] = []
        frame_results: List[EmbedResult] = []
        n_embedded = 0
        n_skipped = 0
        total_clips = 0
        total_dsp_us = 0
        total_rf_us = 0
        total_retries = 0
        total_pkts = 0

        for idx, frame in enumerate(frames):
            is_bit_frame = idx < n_bits
            out_pcm, emb_res, rf_st = self.wireless_send_frame(
                peer_mac=peer_mac,
                session_id=sid,
                frame_idx=idx,
                total_frames=total_frames,
                frame=frame,
                embed=is_bit_frame,
                echo_pcm=is_bit_frame,
                pair=pairs[idx] if is_bit_frame else (0, 0),
                bit=payload_bits[idx] if is_bit_frame else 0,
                delta=delta,
                max_distortion_limit=max_distortion_limit,
                band_high=band_high,
                repetitions=repetitions,
            )
            total_dsp_us += rf_st["dsp_us"]
            total_rf_us += rf_st["rf_us"]
            total_retries += rf_st["retries"]
            total_pkts += rf_st["packets_sent"]
            total_clips += rf_st["clip_count"]

            if is_bit_frame and emb_res is not None:
                frame_results.append(emb_res)
                if emb_res.embedded and out_pcm is not None:
                    n_embedded += 1
                    watermarked.append(out_pcm)
                else:
                    n_skipped += 1
                    watermarked.append(frame.copy())
            else:
                watermarked.append(frame.copy())

        report = EmbedReport(
            n_bits=n_bits,
            n_embedded=n_embedded,
            n_skipped=n_skipped,
            clip_count=total_clips,
            frame_results=frame_results,
        )
        hw_stats = {
            **ping_info,
            "transport": "espnow",
            "peer_mac": format_mac_address(parse_mac_address(peer_mac)),
            "session_id": sid,
            "frames_sent": total_frames,
            "packets_sent": total_pkts,
            "retries": total_retries,
            "total_proc_us": total_dsp_us,
            "mean_proc_ms": round((total_dsp_us / max(1, n_bits)) / 1000.0, 3),
            "total_proc_ms": round(total_dsp_us / 1000.0, 2),
            "rf_ms_per_frame": round((total_rf_us / max(1, total_frames)) / 1000.0, 2),
            "rf_total_ms": round(total_rf_us / 1000.0, 2),
            "ref_bits_sent": True,
            "ref_orig_n_bits": eff_orig_bits,
            "ref_encoded_n_bits": n_bits,
            "ref_rf_ms": round(ref_stats["rf_us"] / 1000.0, 2),
        }
        return watermarked, report, hw_stats
