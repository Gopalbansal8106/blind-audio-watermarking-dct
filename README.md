# DCT-Based Blind Audio Watermarking

A modular Python system that embeds a short binary identification code into digital audio using DCT-II coefficient-pair magnitude comparison, and recovers it **blindly** (no original audio needed at extraction time).

> **Phase 1 baseline** — results are measured, not claimed in advance. See [Experimental Results](#experimental-results) for honest measured numbers.

---

## Table of Contents
1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Algorithm](#algorithm)
4. [Project Structure](#project-structure)
5. [Configuration](#configuration)
6. [CLI Usage](#cli-usage)
7. [Running Tests](#running-tests)
8. [Experimental Results](#experimental-results)
9. [Limitations and Known Issues](#limitations-and-known-issues)
10. [Security Note on Keys](#security-note-on-keys)

---

## Installation

### Requirements
- Python 3.9+
- numpy, scipy, soundfile, matplotlib, pandas, PyYAML, pytest

```bash
cd audio-watermarking
pip install -r requirements.txt
```

Optional: Install [FFmpeg](https://ffmpeg.org/) and add it to PATH to enable the MP3 attack test.

---

## Quick Start

```bash
# Set your key in an environment variable (never hard-code it)
set WATERMARK_KEY=my-demo-key     # Windows
# or: export WATERMARK_KEY=my-demo-key  (Linux/macOS)

# Embed a 32-bit payload
python -m audio_watermarking embed \
  --input  data/input/test_tone.wav \
  --output data/output/watermarked.wav \
  --payload 10110010011010011100101000110101 \
  --key-env WATERMARK_KEY

# Extract the payload blindly (no original audio)
python -m audio_watermarking extract \
  --input data/output/watermarked.wav \
  --output results/extracted_payload.txt \
  --key-env WATERMARK_KEY

# Evaluate (original audio + reference payload → SNR, BER, NC)
python -m audio_watermarking evaluate \
  --original  data/input/test_tone.wav \
  --watermarked data/output/watermarked.wav \
  --payload 10110010011010011100101000110101 \
  --key-env WATERMARK_KEY

# Run the full experiment sweep
python -m audio_watermarking experiment \
  --input data/input/test_tone.wav \
  --payload 10110010011010011100101000110101 \
  --key-env WATERMARK_KEY
```

---

## Interactive Web Dashboard & 2-PC Wi-Fi Mode

Launch the laboratory visualizer dashboard on both PCs (bound to `0.0.0.0` so Wi-Fi peers can connect):

```bash
python web_app/app.py
```
Open **`http://127.0.0.1:5000`** in your local browser on each PC.

### 2-PC Wi-Fi Setup (3 Machine Roles: Sender / Receiver / Test Mode)
1. Clone this same repo onto **PC #1** and **PC #2**, install dependencies (`pip install -r requirements.txt`), connect both PCs to the same Wi-Fi/hotspot, and run `python web_app/app.py` on both.
2. Open **`http://127.0.0.1:5000`** in each PC's browser and pick its **Machine Role** at the top:
   - **`Receiver (PC #2)`**: Shows only this PC's LAN URL (e.g. `http://192.168.1.25:5000`), pairing status, and Blind Decoder (no encoder or original audio).
   - **`Sender (PC #1)`**: Shows only the Encoder Workbench, PC Mic Capture, and Wi-Fi Connection bar. Paste PC #2's URL, click **Connect & Pair** (both dashboards turn green when paired), then click **Send to Receiver PC**.
   - **`Test Mode (Same PC)`**: Shows both Sender and Receiver on a single machine with a 1-click **Use Localhost** button for loopback testing.
3. PC #1 transmits **only `watermarked_transfer.wav` and public framing metadata** (`frame_size`, `band_low`, `band_high`, `n_bits`) — never original audio, key, or payload.
4. PC #2 receives the WAV live and runs **blind extraction** using only its locally entered Shared Key.

**Features:**
- **Interactive 32-Bit Frame Register:** Click any bit chip to inspect its DCT frequency spectrum.
- **DCT-II Spectrum & Pair Inspector:** Visualizes DC exclusion ($0..7$), active embedding band ($8..512$), and PRNG-selected coefficient pairs $(i, j)$ with before/after magnitudes.
- **Robustness Attack Sandbox:** Live testing of AWGN noise, volume gain changes, and resampling round-trips (with option to send the attacked WAV over Wi-Fi).
- **Audio A/B Listening Player:** Listen to original, watermarked, attacked, and Wi-Fi-received audio in the browser.
- **PC Microphone Capture & Probe:** Record a real mic clip (auto-trims leading silence) or run live frame-by-frame DCT probes via HTML5 Web Audio API.

---

## Algorithm

### Embedding

For each payload bit $b$ and corresponding DCT coefficient pair $(i, j)$:

1. Compute DCT-II (ortho normalised) of the audio frame.
2. Let $a = |C_i|$, $b_{\text{val}} = |C_j|$, reference magnitude $M = \max(a, b_{\text{val}}, \varepsilon)$.
3. Required gap: $\delta_{\text{abs}} = \delta \cdot M$.
4. **Bit = 1**: enforce $|C_i| \geq |C_j| + \delta_{\text{abs}}$ by symmetrically adjusting both magnitudes.
5. **Bit = 0**: enforce $|C_j| \geq |C_i| + \delta_{\text{abs}}$ analogously.
6. Signs of coefficients are **preserved**.
7. If the required change exceeds `max_distortion_limit` (fractional), the frame is **skipped and logged** — no silent embedding.
8. Apply IDCT-II to reconstruct the time-domain frame.

**Payload-to-frame mapping**: One bit per frame, sequential. A 32-bit payload requires ≥ 32 frames (≈ 1.49 s at 44.1 kHz with frame_size=2048).

### Extraction (Blind)

For each bit position:

1. Apply same framing + DCT-II to the watermarked (or attacked) audio.
2. Regenerate the same coefficient pair using the shared key + PRNG.
3. Let $a = |C_i|$, $b = |C_j|$.
4. Extract **1** if $a > b$, else **0**.
5. Confidence = $|a - b|$ (reported per bit).

The extractor **never** receives original audio or original coefficients.

### Key / PRNG

- Key → SHA-256 → 32-bit seed → `numpy.random.default_rng` (PCG64).
- Pairs drawn without replacement from the eligible band, excluding DC (index 0).
- Same key + same config → identical pair sequence (deterministic).

### Metrics

| Metric | Formula |
|--------|---------|
| **SNR** | $10 \log_{10}\left(\frac{\sum x^2}{\sum (x-y)^2}\right)$ dB |
| **BER** | $\frac{\text{# wrong bits}}{\text{# total bits}}$ |
| **NC**  | $\frac{1}{N}\sum_i (2r_i - 1)(2e_i - 1)$, where $r_i, e_i \in \{0,1\}$ |

NC ranges from −1 (all flipped) to +1 (perfect match). 0 means random.

---

## Project Structure

```
audio-watermarking/
├── README.md
├── requirements.txt
├── config.yaml                    ← all tunable parameters
├── pyproject.toml
├── conftest.py
├── src/audio_watermarking/
│   ├── __init__.py
│   ├── __main__.py               ← python -m audio_watermarking
│   ├── audio_io.py               ← WAV read/write + validation
│   ├── framing.py                ← non-overlapping frame splitting
│   ├── transforms.py             ← DCT-II / IDCT-II wrappers
│   ├── key_sequence.py           ← deterministic PRNG pair generation
│   ├── embedder.py               ← per-frame bit embedding
│   ├── extractor.py              ← blind per-frame extraction
│   ├── metrics.py                ← SNR, BER, NC
│   ├── attacks.py                ← AWGN, gain, resample, MP3
│   ├── experiments.py            ← sweep runner + CSV + plots
│   └── cli.py                    ← command-line interface
├── tests/
│   ├── test_transforms.py
│   ├── test_framing.py
│   ├── test_key_sequence.py
│   ├── test_embedder_extractor.py
│   ├── test_metrics.py
│   └── test_integration.py
├── data/
│   ├── input/test_tone.wav       ← synthetic 10s test tone (generated)
│   └── output/                   ← watermarked WAVs
└── results/
    ├── metrics.csv               ← full experiment table
    └── plots/                    ← delta_sweep.png, attack_ber.png
```

---

## Configuration

Edit `config.yaml` before running experiments:

```yaml
watermark:
  frame_size: 2048          # 1024 / 2048 / 4096
  delta: 0.1                # embedding strength (fraction of max magnitude)
  payload_bits: 32          # binary ID length
  coeff_band_low: 8         # lowest eligible DCT index (avoids DC)
  coeff_band_high: 512      # highest eligible DCT index
  confidence_threshold: 0.0 # min |a-b| for confident extraction
  max_distortion_limit: 0.5 # max fractional change per coefficient
```

---

## CLI Usage

All commands support `--config path/to/config.yaml` and read the key from an environment variable only.

```bash
# Embed
python -m audio_watermarking embed \
  --input <wav> --output <wav> \
  --payload <binary_string> --key-env WATERMARK_KEY \
  [--frame-size 2048] [--delta 0.1]

# Extract (blind — no original audio)
python -m audio_watermarking extract \
  --input <wav> --output <txt> \
  --key-env WATERMARK_KEY \
  [--payload-bits 32] [--frame-size 2048]

# Evaluate (SNR/BER/NC — uses original audio for SNR only)
python -m audio_watermarking evaluate \
  --original <wav> --watermarked <wav> \
  --payload <binary_string> [--key-env WATERMARK_KEY]

# Full experiment sweep
python -m audio_watermarking experiment \
  --input <wav> --payload <binary_string> --key-env WATERMARK_KEY
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

**Results: 78 / 78 passed** (Python 3.12, pytest 9.2.0)

Test coverage:
- DCT/IDCT round-trip to ≤ 1×10⁻¹⁰ tolerance
- Frame split/reconstruct preserves length and values
- Key determinism, DC avoidance, band enforcement, no duplicates, wrong-key failure verification
- Single-bit embed/extract, sign preservation, silence-pair skipping, distortion limit
- Confidence threshold erasures counted in BER
- Extractor API blindness (no original audio parameter)
- SNR/BER/NC edge cases (silence, perfect match, all-flipped)
- Attacks: AWGN target SNR, gain/clipping, resampling round-trip, missing-FFmpeg MP3 skip
- CLI embed → extract → evaluate round-trip and experiment SNR tracking
- Flask endpoints: process, attack, silence-trimmed upload, 2-PC Wi-Fi transfer & blind decode
- WAV clipping reported (not silent) & format validation (wrong SR, stereo, missing file)

---

## Experimental Results

### 1. Real Audio Benchmark (`music.wav`, 17.50 s, 44.1 kHz mono, `max_distortion_limit=50.0`)

| frame_size | delta | Baseline SNR (dB) | Baseline BER | Baseline NC | Bits skipped |
|-----------|-------|-------------------|--------------|-------------|-------------|
| 1024      | 0.05  | 57.4              | 0.062        | 0.875       | 2/32        |
| 2048      | 0.05  | 52.3              | **0.000**    | **1.000**   | 0/32        |
| 2048      | 0.10  | 51.8              | **0.000**    | **1.000**   | 0/32        |
| 2048      | 0.50  | 48.6              | **0.000**    | **1.000**   | 0/32        |
| 4096      | 0.10  | 42.8              | **0.000**    | **1.000**   | 0/32        |
| 4096      | 0.50  | 39.7              | **0.000**    | **1.000**   | 0/32        |

- **Gain attacks (`-6 dB`, `-3 dB`, `+3 dB`, `+6 dB`)** at `fs=2048, delta=0.10`: **BER = 0.000**, **NC = 1.000** (pairwise magnitude ordering is gain-invariant).
- **AWGN attacks** at `fs=4096, delta=0.50`: `AWGN 40 dB` → **BER = 0.000**, `AWGN 30 dB` → **BER = 0.000**, `AWGN 20 dB` → **BER = 0.031**.
- **AWGN attacks** at `fs=2048, delta=0.10`: `AWGN 40 dB` → **BER = 0.094**, `AWGN 30 dB` → **BER = 0.125**, `AWGN 20 dB` → **BER = 0.250**.
- **Resampling (`fs=1024, delta=0.01`)**: `22.05 kHz` → **BER = 0.125**, `48 kHz` → **BER = 0.094**.
- **MP3 compression**: `SKIPPED` (FFmpeg not installed on test host).

### 2. Earlier Synthetic Tone Baseline (`test_tone.wav`, `max_distortion_limit=0.5`)

> **Audio**: Synthetic composite sine tone (440 + 880 + 1760 + 2640 Hz, 10 s, 44.1 kHz mono 16-bit PCM).
> **Key**: Demo key (not a real secret). **Do not use demo keys in production.**
> **Payload**: 32-bit ID `10110010011010011100101000110101`.

### Key Observations

**1. High skip rate on synthetic tone**

The test tone has sparse DCT energy (only a few large coefficients). For frame_size=1024, **9/32 bits (28%)** were skipped because the pair's coefficients were near-zero, and forcing the required gap would exceed `max_distortion_limit`. Skipped frames are left unmodified; their bits are extracted as whatever the unmodified pair happens to produce.

**Implication**: Use real broadband audio (speech, music) for meaningful baseline BER. The skip rate will be much lower.

### Measured Baselines (no attack, demo key, synthetic tone)

| frame_size | delta | SNR (dB) | BER  | NC    | Bits skipped |
|-----------|-------|----------|------|-------|-------------|
| 1024      | 0.01  | 78.6     | 0.281| 0.438 | 9/32        |
| 1024      | 0.10  | 72.6     | 0.281| 0.438 | 9/32        |
| 1024      | 0.50  | 62.5     | 0.312| 0.375 | 10/32       |
| 2048      | 0.01  | 74.8     | 0.344| 0.312 | 11/32       |
| 2048      | 0.10  | 82.9     | 0.375| 0.250 | 12/32       |
| 2048      | 0.50  | 64.0     | 0.438| 0.125 | 14/32       |
| 4096      | 0.01  | 79.6     | 0.344| 0.313 | 11/32       |
| 4096      | 0.10  | 77.3     | 0.344| 0.313 | 11/32       |
| 4096      | 0.50  | 71.1     | 0.375| 0.250 | 12/32       |

> BER on a synthetic tone is **not representative**. It reflects the skip-rate problem, not the algorithm's inherent accuracy on real audio. Do not interpret these as system performance claims.

### Attack Robustness (fs=1024, delta=0.01, demo key, synthetic tone)

| Attack        | BER   | NC    |
|---------------|-------|-------|
| Baseline      | 0.281 | 0.438 |
| AWGN 40 dB    | 0.344 | 0.312 |
| AWGN 30 dB    | 0.344 | 0.312 |
| AWGN 20 dB    | 0.406 | 0.188 |
| Gain −6 dB    | 0.281 | 0.438 |
| Gain +3 dB    | 0.281 | 0.438 |
| Resample 22kHz| 0.281 | 0.438 |
| MP3 128 kbps  | SKIP (FFmpeg not found) |

> Gain changes do not affect magnitude ratios → BER unchanged. AWGN adds noise that disrupts weak pairs. Resampling round-trip preserved ratios on this test.

---

## Limitations and Known Issues

1. **High skip rate on sparse signals**: The distortion limit correctly prevents excessive modification of near-silent coefficient pairs. Use broadband real audio for meaningful results.
2. **No error correction**: Skipped bits produce unreliable extracted bits. ECC or repetition coding is Phase 2 work.
3. **No frame overlap**: Non-overlapping frames are simpler but may cause boundary artifacts. Configurable for future work.
4. **MP3 test requires FFmpeg**: Skipped automatically if not installed; results will show `SKIP`.
5. **Mono 44.1 kHz 16-bit PCM only**: Stereo/other rates raise a clear `AudioFormatError`.
6. **Key security**: The key seeds location selection, not payload encryption. A known-plaintext adversary who can compare watermarked and unwatermarked audio can discover the pairs. See [Security Note](#security-note-on-keys).
7. **BER > 0 on unattacked baseline**: This is expected for skipped frames and is honest. BER = 0 is not claimed.

---

## Security Note on Keys

The shared key is used **only** to deterministically select DCT coefficient pairs. It is not encryption. It does not:
- Encrypt the payload
- Authenticate ownership
- Prevent watermark removal or forgery by an attacker with both original and watermarked audio

**Key handling rules:**
- Load the key from an environment variable (`--key-env WATERMARK_KEY`) or interactive prompt.
- The key is never logged, printed, stored in output files, or echoed to the terminal.
- Never commit real keys to source control or screenshots.
- The `demo-key-for-experiments-only` key in examples is not a real secret.

---

## Next Steps (Phase 2)

- [ ] Test on real speech/music audio (broadband DCT energy reduces skip rate)
- [ ] Implement majority-vote repetition or BCH/Reed-Solomon ECC for robustness
- [ ] Tune eligible coefficient band via experiments on real audio
- [ ] Install FFmpeg and run MP3 attack
- [ ] Explore frame overlap and synchronization markers
- [ ] Measure latency for streaming applicability
