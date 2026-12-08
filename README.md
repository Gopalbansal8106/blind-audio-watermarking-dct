# DCT-Based Blind Audio Watermarking

A modular Python system and interactive Flask visualizer that embeds a short binary identification code into digital audio using DCT-II coefficient-pair magnitude comparison, and recovers it **blindly** (no original audio needed at extraction time).

Supports **three dashboard roles** out of the box from the same repository:
- **Sender (PC #1)** — encodes WAV/MP3 files or live PC microphone recordings and sends watermarked audio over Wi-Fi.
- **Receiver (PC #2)** — receives only the watermarked WAV + public framing metadata and runs **strictly blind extraction** with its shared key.
- **Test Mode (Same PC)** — runs both Sender and Receiver on a single machine via local loopback (`127.0.0.1`).

---

## Table of Contents
1. [Setup on a New PC (Clone & Install)](#setup-on-a-new-pc-clone--install)
2. [2-PC Wi-Fi Demo Guide](#2-pc-wi-fi-demo-guide)
3. [Single-PC Test Mode & Mic Recording](#single-pc-test-mode--mic-recording)
4. [Algorithm & Auto Band Selection](#algorithm--auto-band-selection)
5. [Project Structure](#project-structure)
6. [CLI Usage](#cli-usage)
7. [Running Tests](#running-tests)
8. [Experimental Results](#experimental-results)
9. [Limitations and Known Issues](#limitations-and-known-issues)
10. [Security Note on Keys](#security-note-on-keys)

---

## Setup on a New PC (Clone & Install)

### Requirements
- Python 3.9+ (tested on Python 3.12)
- Both PCs connected to the **same Wi-Fi network or mobile hotspot**

```bash
# 1. Clone (or pull latest if already cloned)
git clone https://github.com/Gopalbansal8106/blind-audio-watermarking-dct.git
cd blind-audio-watermarking-dct

# If already cloned earlier, just pull updates:
git pull origin main

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Verify everything passes on this PC
python -m pytest tests/ -q

# 4. Start the web dashboard (binds to 0.0.0.0:5000 for Wi-Fi access)
python web_app/app.py
```

When `python web_app/app.py` starts, it prints two URLs in the terminal:
- **Local browser URL** (use this on the machine itself, especially for microphone access): `http://127.0.0.1:5000`
- **Wi-Fi Receiver URL** (paste into the Sender PC): e.g. `http://192.168.1.41:5000`

> [!IMPORTANT]
> **Windows Firewall note (PC #2):** The first time you run `python web_app/app.py` on Windows, Windows Defender Firewall may prompt you to allow Python. Allow access on your current network (Private/Public) so PC #1 can connect to port `5000`.
>
> Fresh clones have an empty `data/input/` folder (`.wav` files are gitignored). The dashboard automatically generates `data/input/test_tone.wav` if needed, or you can upload any WAV/MP3 or record from your microphone.

---

## 2-PC Wi-Fi Demo Guide

### Step 1 — Start **PC #2 (Receiver)**
1. Run `python web_app/app.py` on PC #2.
2. Open **`http://127.0.0.1:5000`** in PC #2's browser.
3. Click **`Receiver (PC #2)`** in the **Machine Role** bar at the top.
   - All encoder controls are hidden; PC #2 never loads original audio.
   - Note the displayed **Receiver URL** (e.g., `http://192.168.1.41:5000`).
4. Make sure **Shared Key** on PC #2 matches PC #1 (default demo key: `secret-demo-key-2026`).

### Step 2 — Start **PC #1 (Sender)**
1. Run `python web_app/app.py` on PC #1.
2. Open **`http://127.0.0.1:5000`** in PC #1's browser and select **`Sender (PC #1)`**.
3. Choose an audio clip (`Upload Audio`, `test_tone.wav`, or record live in **PC Microphone Capture & Probe**).
4. Leave **Frequency Band** on **`Auto (Best Fit)`** and **Error Resilience** on **`Auto (1x or 3x Vote)`** (or pick manually), then click **Embed & Extract**.
5. In the **2-PC Wi-Fi Connection** bar, enter PC #2's Receiver URL (e.g., `http://192.168.1.41:5000`) and click **Connect & Pair**.
   - Both PC #1 (`Connected: ...`) and PC #2 (`Paired: ...`) turn green when paired.
6. Click **Send to Receiver PC**.
   - PC #1 sends **only** `watermarked_transfer.wav` and public framing parameters (`frame_size`, `band_low`, `band_high`, `n_bits`, `repetitions`). Original audio, key, and payload never leave PC #1.
   - *(Optional robustness demo:)* Apply an attack in **Robustness & Attack Sandbox**, check **Send Attacked Copy**, and click **Send to Receiver PC**.

### Step 3 — Verify on **PC #2 (Receiver)**
- PC #2 automatically receives the WAV, updates its `Band` and `Coding` fields, and blindly extracts the 32-bit ID.
- Try changing **Shared Key** on PC #2 to a wrong key and clicking **Blindly Extract** to demonstrate wrong-key failure.

---

## Single-PC Test Mode & Mic Recording

To test the entire 2-PC flow on **one laptop**:
1. Run `python web_app/app.py` and open **`http://127.0.0.1:5000/?role=test`**.
2. Select **`Test Mode (Same PC)`**.
3. Click **Embed & Extract**, click **Use Localhost** → **Connect & Pair** → **Send to Receiver PC**.
4. Open the **PC #2 · Blind Decoder (Wi-Fi / File)** tab to inspect the received WAV decoded blindly.

**Recording from PC Microphone:**
1. Open the **PC Microphone Capture & Probe** tab (must be accessed via `http://127.0.0.1:5000`).
2. Click **Record Mic Clip (for Watermarking)**, speak/play audio for ~3+ seconds, and click **Stop & Load Clip into Encoder**.
3. Leading/trailing silence is automatically trimmed before embedding.

---

## ESP32 Hardware Acceleration (USB Coprocessor)

You can offload per-frame orthonormal DCT-II / IDCT-II and pairwise bit embedding or blind extraction onto a physical **ESP32** (`ESP32-D0WD-V3` or compatible) connected over USB Serial (`921600` baud, CRC-16-CCITT framed packets):

1. **Flash firmware** (requires Arduino IDE or `arduino-cli` with `esp32:esp32` core):
   ```powershell
   arduino-cli compile --fqbn esp32:esp32:esp32 esp32/watermark_dsp_node/watermark_dsp_node.ino
   arduino-cli upload -p COM11 --fqbn esp32:esp32:esp32 esp32/watermark_dsp_node/watermark_dsp_node.ino
   ```
   *(Replace `COM11` with your board's USB COM port.)*
2. In **Encoder Workbench** (`DSP Compute Engine`) or **PC #2 Blind Decoder** (`Decoder Compute Engine`), switch from **Python CPU (NumPy/SciPy)** to **ESP32 Hardware (USB Serial)**.
3. Select the USB COM port (or leave auto-detected), click **Test ESP32** to verify chip MHz/heap/MAC telemetry, then run **Embed & Extract** or **Blindly Extract** — the dashboard displays live hardware per-frame compute timing (`ms/f`).

### Direct ESP32 ↔ ESP32 Wireless Transfer (ESP-NOW RF)
When both PC #1 and PC #2 (or two USB ports on a single test PC) have flashed ESP32 boards connected:
1. On **PC #2 · Blind Decoder**, select the receiver COM port and click **Listen ESP-NOW**.
2. On **PC #1 · Encoder Workbench**, set **DSP Compute Engine** to **ESP32 + ESP-NOW Wireless (ESP → ESP)** (or switch the Transfer Bar to **ESP32 ESP-NOW (RF)**), click **Scan Peers** to auto-detect the receiver's MAC, and run **Embed & Extract** (or **Send via ESP-NOW**).
3. Frames embed on **ESP32 #1**, travel directly over 2.4 GHz **ESP-NOW** with 64-bit chunk bitmap ARQ & zero packet loss (no laptop-to-laptop Wi-Fi required), reconstruct on **ESP32 #2**, and blindly extract on **ESP32 #2**.
4. **LED Indicators (`GPIO 2` / `D2` → `220–330 Ω` resistor → `GND`, synced with onboard blue LED)**: The Sender ESP32 LED stays **solid ON** while transmitting and turns **OFF** when finished; the Receiver ESP32 LED turns **solid ON** once the full transmission finishes arriving.

---

## Algorithm & Auto Band Selection

### Embedding
For each payload bit $b$ and corresponding DCT coefficient pair $(i, j)$:

1. Compute DCT-II (ortho normalised) of the 2048-sample audio frame.
2. Let $a = |C_i|$, $b_{\text{val}} = |C_j|$, reference magnitude $M = \max(a, b_{\text{val}}, \varepsilon)$.
3. Required gap: $\delta_{\text{abs}} = \delta \cdot M$.
4. **Bit = 1**: enforce $|C_i| \geq |C_j| + \delta_{\text{abs}}$ symmetrically while preserving signs.
5. **Bit = 0**: enforce $|C_j| \geq |C_i| + \delta_{\text{abs}}$ analogously.
6. Pure silence pairs and pairs exceeding `max_distortion_limit` are **skipped and reported** (never silently distorted).
7. Apply IDCT-II and quantise safely to 16-bit PCM WAV (reporting any clipping).

### Auto Band & Repetition Coding
Speech energy often rolls off sharply above ~1.5–2.7 kHz compared to mastered music, which can cause extreme magnitude imbalances in `[8..512)` on short voice clips.
- **`Auto (Best Fit)`** tests `(1x, [8..512]) → (1x, [8..256]) → (1x, [8..128])` followed by `3x` majority voting `(3x, [8..512]) → (3x, [8..256]) → (3x, [8..128])` against simulated 16-bit PCM quantisation, selecting the widest/highest-SNR option with `BER = 0.0` and `0` skipped frames.
- **`3x Majority Vote`** repeats the payload 3× across sequential frames (requires `≥ 96` frames ≈ `4.46 s` at `N=2048`) and takes a per-bit majority vote on extraction.

### Extraction (Blind)
1. Apply identical framing + DCT-II to the watermarked (or attacked) audio.
2. Regenerate the pair sequence from the shared key (`SHA-256 → 32-bit seed → PCG64`).
3. Output **1** if $|C_i| > |C_j|$ else **0**, with margin confidence $|a - b|$.
4. Collapse repeated copies by majority vote if `repetitions > 1`.

The extractor **never** accepts original audio or original coefficients.

### Metrics

| Metric | Formula |
|--------|---------|
| **SNR** | $10 \log_{10}\left(\frac{\sum x^2}{\sum (x-y)^2}\right)$ dB |
| **BER** | $\frac{\text{# wrong or erased bits}}{\text{# total bits}}$ |
| **NC**  | $\frac{1}{N}\sum_i (2r_i - 1)(2e_i - 1)$, where $r_i, e_i \in \{0,1\}$ (+1 = match, 0 = random, −1 = inverted) |

---

## Project Structure

```
audio-watermarking/
├── README.md
├── requirements.txt
├── config.yaml                    ← tunable CLI/experiment parameters
├── pyproject.toml
├── conftest.py
├── src/audio_watermarking/
│   ├── __init__.py
│   ├── __main__.py                ← python -m audio_watermarking
│   ├── audio_io.py                ← WAV read/write + validation + test tone
│   ├── framing.py                 ← non-overlapping frame splitting
│   ├── transforms.py              ← ortho DCT-II / IDCT-II wrappers
│   ├── key_sequence.py            ← deterministic PRNG pair generation
│   ├── embedder.py                ← pairwise embedding + repeat_payload
│   ├── extractor.py               ← blind extraction + majority-vote decoding
│   ├── metrics.py                 ← SNR, BER (with erasure mask), NC
│   ├── attacks.py                 ← AWGN, gain, resample, MP3
│   ├── experiments.py             ← sweep runner + CSV + plots
│   ├── cli.py                     ← command-line interface
│   └── esp32_bridge.py            ← PySerial CRC-16 USB coprocessor bridge
├── esp32/
│   └── watermark_dsp_node/
│       └── watermark_dsp_node.ino ← ESP32 float32 Makhoul DCT-II + embed/extract firmware
├── web_app/
│   ├── app.py                     ← Flask + Socket.IO 2-PC server & Auto selector
│   ├── templates/index.html       ← 3-role dashboard UI
│   └── static/
│       ├── css/dashboard.css
│       └── js/dashboard.js
├── tests/
│   ├── test_transforms.py
│   ├── test_framing.py
│   ├── test_key_sequence.py
│   ├── test_embedder_extractor.py
│   ├── test_metrics.py
│   ├── test_integration.py
│   ├── test_attacks.py
│   ├── test_cli_and_experiments.py
│   ├── test_web_app.py
│   └── test_esp32_bridge.py
├── data/
│   ├── input/                     ← input clips (.wav ignored by git)
│   └── output/                    ← watermarked & received WAVs (ignored by git)
└── results/
    ├── metrics.csv                ← experiment sweep table
    └── plots/                     ← delta_sweep.png, attack_ber.png
```

---

## CLI Usage

All CLI commands support `--config path/to/config.yaml` and read the key from an environment variable (never hard-coded in commands):

```bash
set WATERMARK_KEY=my-demo-key     # Windows cmd
# $env:WATERMARK_KEY="my-demo-key"  # PowerShell
# export WATERMARK_KEY=my-demo-key  # Linux/macOS

# Embed (supports --band-high 128|256|512 and --repetitions 1|3)
python -m audio_watermarking embed \
  --input  data/input/test_tone.wav \
  --output data/output/watermarked.wav \
  --payload 10110010011010011100101000110101 \
  --key-env WATERMARK_KEY \
  [--frame-size 2048] [--delta 0.1] [--band-high 256] [--repetitions 1]

# Extract (blind — no original audio)
python -m audio_watermarking extract \
  --input data/output/watermarked.wav \
  --output results/extracted_payload.txt \
  --key-env WATERMARK_KEY \
  [--payload-bits 32] [--frame-size 2048] [--band-high 256] [--repetitions 1]

# Evaluate (SNR/BER/NC — uses original audio for SNR only)
python -m audio_watermarking evaluate \
  --original  data/input/test_tone.wav \
  --watermarked data/output/watermarked.wav \
  --payload 10110010011010011100101000110101 \
  --key-env WATERMARK_KEY

# Full experiment sweep
python -m audio_watermarking experiment \
  --input data/input/test_tone.wav \
  --payload 10110010011010011100101000110101 \
  --key-env WATERMARK_KEY
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

**Results: 82 / 82 passed** (Python 3.12, pytest 9.2.0)

Test coverage includes:
- DCT/IDCT round-trip to ≤ 1×10⁻¹⁰ tolerance
- Frame split/reconstruct length and sample preservation
- Key determinism, DC avoidance, band bounds, duplicate prevention, and wrong-key failure verification
- Single-bit embed/extract, sign preservation, silence-pair skip, distortion limit, and 3× repetition voting
- Confidence threshold erasures counted in BER
- Extractor API blindness (asserts no original audio parameter exists)
- SNR/BER/NC edge cases
- Attacks: AWGN target SNR, gain/clipping, resampling round-trip, missing-FFmpeg MP3 skip
- CLI `embed → extract → evaluate` round-trip and experiment attacked-SNR tracking
- Flask endpoints: process, invalid-payload 400s, attack, silence-trimmed mic upload, 2-PC pairing handshake, Auto band selection, and blind Wi-Fi transfer/decode
- WAV clipping reporting and format validation

---

## Experimental Results

### 1. Real Music Benchmark (`music.wav`, 17.50 s, 44.1 kHz mono, `max_distortion_limit=50.0`)

| frame_size | delta | Baseline SNR (dB) | Baseline BER | Baseline NC | Bits skipped |
|-----------|-------|-------------------|--------------|-------------|-------------|
| 1024      | 0.05  | 57.4              | 0.062        | 0.875       | 2/32        |
| 2048      | 0.05  | 52.3              | **0.000**    | **1.000**   | 0/32        |
| 2048      | 0.10  | 51.8              | **0.000**    | **1.000**   | 0/32        |
| 2048      | 0.50  | 48.6              | **0.000**    | **1.000**   | 0/32        |
| 4096      | 0.10  | 42.8              | **0.000**    | **1.000**   | 0/32        |
| 4096      | 0.50  | 39.7              | **0.000**    | **1.000**   | 0/32        |

- **Gain attacks (`-6 dB`, `-3 dB`, `+3 dB`, `+6 dB`)** at `fs=2048, delta=0.10`: **BER = 0.000**, **NC = 1.000**.
- **AWGN attacks** at `fs=4096, delta=0.50`: `AWGN 40 dB` → **BER = 0.000**, `AWGN 30 dB` → **BER = 0.000**, `AWGN 20 dB` → **BER = 0.031**.
- **AWGN attacks** at `fs=2048, delta=0.10`: `AWGN 40 dB` → **BER = 0.094**, `AWGN 30 dB` → **BER = 0.125**, `AWGN 20 dB` → **BER = 0.250**.
- **Resampling (`fs=1024, delta=0.01`)**: `22.05 kHz` → **BER = 0.125**, `48 kHz` → **BER = 0.094**.
- **MP3 compression**: `SKIPPED` (FFmpeg not installed on test host).

### 2. Live Mic Voice Recordings (`delta=0.10`, `Auto (Best Fit)`)

- `3.55 s` voice clip: Auto chose `[8..128], 1x` → **BER = 0.000**, `SNR = 37.08 dB`
- `4.85 s` voice clip: Auto chose `[8..512], 1x` → **BER = 0.000**, `SNR = 42.70 dB`
- `6.82 s` voice clip: Auto chose `[8..128], 1x` → **BER = 0.000**, `SNR = 42.99 dB`

---

## Limitations and Known Issues

1. **Digital transfer vs. speaker-to-mic over air**: File/Wi-Fi HTTP transfers keep sample-exact `2048`-sample frame boundaries. Over-the-air speaker-to-microphone playback is not supported without synchronization preambles.
2. **No frame overlap**: Non-overlapping frames keep the baseline simple; overlapping windows are future work.
3. **MP3 test requires FFmpeg**: Skipped automatically if FFmpeg is not in PATH.
4. **Mono 44.1 kHz 16-bit PCM WAV core**: CLI requires mono 44.1 kHz WAV; the Flask dashboard automatically downmixes/resamples uploaded WAV/MP3 files to 44.1 kHz mono.
5. **Key security**: The shared key seeds PRNG location selection, not payload encryption. See [Security Note on Keys](#security-note-on-keys).

---

## Security Note on Keys

The shared key is used **only** to deterministically select DCT coefficient pairs. It is not encryption and does not authenticate ownership or prevent removal/forgery by an adversary who has both original and watermarked audio.
- Never commit real keys to git or screenshots.
- In CLI mode, load keys via `--key-env WATERMARK_KEY` or interactive prompt.
