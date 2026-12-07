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
        self._send_packet("X", header + pcm16.tobytes())
        pl = self._recv_packet("x")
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
