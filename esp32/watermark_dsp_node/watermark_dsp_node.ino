/*
 * watermark_dsp_node.ino — ESP32 DCT-II Blind Audio Watermarking DSP Coprocessor
 *
 * Runs on ESP32 / ESP32-S3 at 240 MHz.
 * Computes O(N log N) Makhoul FFT-based DCT-II and IDCT-II (norm='ortho') in float32,
 * executes pairwise magnitude embedding and blind extraction on-chip, and communicates
 * over USB Serial (921600 baud) with CRC-16 framed binary packets.
 *
 * Compatible with both Sender (CMD='E') and Blind Receiver (CMD='X') roles.
 */

#include <Arduino.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "esp_mac.h"
#include "esp_timer.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const uint32_t SERIAL_BAUD = 921600;
static const uint16_t MAX_N = 4096;
static const uint8_t LED_PIN = 2;  // Standard ESP32 DevKit onboard blue LED
static const float EPSILON = 1e-8f;
static const uint8_t FW_VERSION = 1;

// Static DSP workspace in DRAM (avoids stack overflow)
static float fft_re[MAX_N];
static float fft_im[MAX_N];
static float dct_buf[MAX_N];
static float time_buf[MAX_N];
static int16_t pcm_buf[MAX_N];
static uint8_t rx_payload[16 + MAX_N * 2];
static uint8_t tx_payload[16 + MAX_N * 2];

// ---------------------------------------------------------------------------
// CRC-16-CCITT (poly 0x1021, init 0xFFFF)
// ---------------------------------------------------------------------------
static uint16_t crc16_update(uint16_t crc, const uint8_t *data, size_t len) {
  for (size_t i = 0; i < len; i++) {
    crc ^= (uint16_t)data[i] << 8;
    for (uint8_t b = 0; b < 8; b++) {
      if (crc & 0x8000) {
        crc = (uint16_t)((crc << 1) ^ 0x1021);
      } else {
        crc = (uint16_t)(crc << 1);
      }
    }
  }
  return crc;
}

// ---------------------------------------------------------------------------
// In-place Radix-2 Cooley-Tukey Complex FFT (inverse=false -> FFT, true -> IFFT)
// ---------------------------------------------------------------------------
static void fft_radix2(float *re, float *im, uint16_t n, bool inverse) {
  // Bit-reversal permutation
  uint16_t j = 0;
  for (uint16_t i = 1; i < n; i++) {
    uint16_t bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      float tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      float ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  float dir = inverse ? 1.0f : -1.0f;
  for (uint16_t len = 2; len <= n; len <<= 1) {
    uint16_t half = len >> 1;
    float angle = dir * (2.0f * (float)M_PI / (float)len);
    float wlen_re = cosf(angle);
    float wlen_im = sinf(angle);

    for (uint16_t i = 0; i < n; i += len) {
      float w_re = 1.0f;
      float w_im = 0.0f;
      for (uint16_t k = 0; k < half; k++) {
        uint16_t idx1 = i + k;
        uint16_t idx2 = idx1 + half;

        float u_re = re[idx1];
        float u_im = im[idx1];
        float v_re = re[idx2] * w_re - im[idx2] * w_im;
        float v_im = re[idx2] * w_im + im[idx2] * w_re;

        re[idx1] = u_re + v_re;
        im[idx1] = u_im + v_im;
        re[idx2] = u_re - v_re;
        im[idx2] = u_im - v_im;

        float next_w_re = w_re * wlen_re - w_im * wlen_im;
        w_im = w_re * wlen_im + w_im * wlen_re;
        w_re = next_w_re;
      }
    }
  }

  if (inverse) {
    float inv_n = 1.0f / (float)n;
    for (uint16_t i = 0; i < n; i++) {
      re[i] *= inv_n;
      im[i] *= inv_n;
    }
  }
}

// ---------------------------------------------------------------------------
// Makhoul O(N log N) Orthonormal DCT-II & IDCT-II (matches scipy.fft norm='ortho')
// ---------------------------------------------------------------------------
static void dct2_ortho(const float *x, float *out_c, uint16_t n) {
  uint16_t half = n >> 1;
  for (uint16_t k = 0; k < half; k++) {
    fft_re[k] = x[2 * k];
    fft_re[n - 1 - k] = x[2 * k + 1];
  }
  memset(fft_im, 0, sizeof(float) * n);

  fft_radix2(fft_re, fft_im, n, false);

  float scale0 = sqrtf(1.0f / (float)n);
  float scale_k = sqrtf(2.0f / (float)n);
  float base_step = -(float)M_PI / (2.0f * (float)n);

  for (uint16_t k = 0; k < n; k++) {
    float ang = base_step * (float)k;
    float c_ang = cosf(ang);
    float s_ang = sinf(ang);
    float real_part = fft_re[k] * c_ang - fft_im[k] * s_ang;
    out_c[k] = real_part * (k == 0 ? scale0 : scale_k);
  }
}

static void idct2_ortho(const float *c, float *out_x, uint16_t n) {
  fft_re[0] = c[0] * sqrtf((float)n);
  fft_im[0] = 0.0f;

  float scale_k = sqrtf((float)n / 2.0f);
  float base_step = (float)M_PI / (2.0f * (float)n);

  for (uint16_t k = 1; k < n; k++) {
    float z_re = scale_k * c[k];
    float z_im = -scale_k * c[n - k];
    float ang = base_step * (float)k;
    float c_ang = cosf(ang);
    float s_ang = sinf(ang);
    fft_re[k] = z_re * c_ang - z_im * s_ang;
    fft_im[k] = z_re * s_ang + z_im * c_ang;
  }

  fft_radix2(fft_re, fft_im, n, true);

  uint16_t half = n >> 1;
  for (uint16_t k = 0; k < half; k++) {
    out_x[2 * k] = fft_re[k];
    out_x[2 * k + 1] = fft_re[n - 1 - k];
  }
}

// ---------------------------------------------------------------------------
// Pairwise Magnitude Embedding & Blind Extraction
// ---------------------------------------------------------------------------
// Returns: 0 = embedded, 1 = skipped (distortion limit / silence)
static uint8_t embed_bit_coeffs(
    float *c,
    uint16_t idx_i,
    uint16_t idx_j,
    uint8_t bit,
    float delta,
    float max_distortion_limit,
    float *out_distortion
) {
  float a_raw = c[idx_i];
  float b_raw = c[idx_j];
  float a_mag = fabsf(a_raw);
  float b_mag = fabsf(b_raw);

  if (a_mag <= EPSILON && b_mag <= EPSILON) {
    *out_distortion = 0.0f;
    return 1;
  }

  float ref_mag = a_mag > b_mag ? a_mag : b_mag;
  if (ref_mag < EPSILON) ref_mag = EPSILON;
  float required_gap = delta * ref_mag;

  float sign_i = (a_raw < 0.0f) ? -1.0f : 1.0f;
  float sign_j = (b_raw < 0.0f) ? -1.0f : 1.0f;

  float new_a = a_mag;
  float new_b = b_mag;

  if (bit == 1) {
    float gap = a_mag - b_mag;
    if (gap >= required_gap) {
      *out_distortion = 0.0f;
      return 0;
    }
    float shortage = required_gap - gap;
    new_a = a_mag + shortage * 0.5f;
    new_b = b_mag - shortage * 0.5f;
    if (new_b < 0.0f) {
      new_a += fabsf(new_b);
      new_b = 0.0f;
    }
  } else {
    float gap = b_mag - a_mag;
    if (gap >= required_gap) {
      *out_distortion = 0.0f;
      return 0;
    }
    float shortage = required_gap - gap;
    new_b = b_mag + shortage * 0.5f;
    new_a = a_mag - shortage * 0.5f;
    if (new_a < 0.0f) {
      new_b += fabsf(new_a);
      new_a = 0.0f;
    }
  }

  if (a_mag > EPSILON) {
    float frac_a = fabsf(new_a - a_mag) / a_mag;
    if (frac_a > max_distortion_limit) {
      *out_distortion = 0.0f;
      return 1;
    }
  }
  if (b_mag > EPSILON) {
    float frac_b = fabsf(new_b - b_mag) / b_mag;
    if (frac_b > max_distortion_limit) {
      *out_distortion = 0.0f;
      return 1;
    }
  }

  float da = new_a - a_mag;
  float db = new_b - b_mag;
  *out_distortion = sqrtf((da * da + db * db) * 0.5f);
  c[idx_i] = sign_i * new_a;
  c[idx_j] = sign_j * new_b;
  return 0;
}

// ---------------------------------------------------------------------------
// Serial Binary Protocol Helpers
// ---------------------------------------------------------------------------
static bool read_exact(uint8_t *dst, size_t n, uint32_t timeout_ms) {
  size_t got = 0;
  uint32_t start = millis();
  while (got < n) {
    int avail = Serial.available();
    if (avail > 0) {
      size_t to_read = n - got;
      if ((size_t)avail < to_read) to_read = (size_t)avail;
      size_t r = Serial.readBytes(dst + got, to_read);
      got += r;
      start = millis();
    } else {
      if (millis() - start > timeout_ms) return false;
      delayMicroseconds(50);
    }
  }
  return true;
}

static void send_packet(uint8_t cmd, const uint8_t *payload, uint16_t len) {
  uint8_t hdr[5];
  hdr[0] = 0xAA;
  hdr[1] = 0x55;
  hdr[2] = cmd;
  hdr[3] = (uint8_t)(len & 0xFF);
  hdr[4] = (uint8_t)((len >> 8) & 0xFF);

  uint16_t crc = 0xFFFF;
  crc = crc16_update(crc, &hdr[2], 3);
  if (len > 0) crc = crc16_update(crc, payload, len);

  uint8_t tail[2];
  tail[0] = (uint8_t)(crc & 0xFF);
  tail[1] = (uint8_t)((crc >> 8) & 0xFF);

  Serial.write(hdr, 5);
  if (len > 0) Serial.write(payload, len);
  Serial.write(tail, 2);
  Serial.flush();
}

static inline uint16_t read_u16(const uint8_t *p) {
  return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline void write_u16(uint8_t *p, uint16_t v) {
  p[0] = (uint8_t)(v & 0xFF);
  p[1] = (uint8_t)((v >> 8) & 0xFF);
}

static inline void write_u32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xFF);
  p[1] = (uint8_t)((v >> 8) & 0xFF);
  p[2] = (uint8_t)((v >> 16) & 0xFF);
  p[3] = (uint8_t)((v >> 24) & 0xFF);
}

static inline float read_f32(const uint8_t *p) {
  float v;
  memcpy(&v, p, sizeof(float));
  return v;
}

static inline void write_f32(uint8_t *p, float v) {
  memcpy(p, &v, sizeof(float));
}

static bool is_valid_power_of_two_n(uint16_t n) {
  return (n >= 64 && n <= MAX_N && (n & (n - 1)) == 0);
}

// ---------------------------------------------------------------------------
// Packet Handlers
// ---------------------------------------------------------------------------
static void handle_ping() {
  uint16_t mhz = (uint16_t)getCpuFrequencyMhz();
  uint32_t heap = (uint32_t)ESP.getFreeHeap();
  uint8_t mac[6] = {0};
  esp_read_mac(mac, ESP_MAC_WIFI_STA);

  write_u16(&tx_payload[0], mhz);
  write_u32(&tx_payload[2], heap);
  memcpy(&tx_payload[6], mac, 6);
  tx_payload[12] = FW_VERSION;
  write_u16(&tx_payload[13], MAX_N);
  send_packet('p', tx_payload, 15);
}

static void handle_embed(const uint8_t *pl, uint16_t len) {
  if (len < 15) return;
  uint16_t idx_i = read_u16(&pl[0]);
  uint16_t idx_j = read_u16(&pl[2]);
  uint8_t bit = pl[4];
  float delta = read_f32(&pl[5]);
  float max_dist = read_f32(&pl[9]);
  uint16_t n = read_u16(&pl[13]);

  if (!is_valid_power_of_two_n(n) || len != 15 + 2 * n || idx_i >= n || idx_j >= n || bit > 1) {
    tx_payload[0] = 2;  // bad args
    write_u32(&tx_payload[1], 0);
    write_f32(&tx_payload[5], 0.0f);
    write_u16(&tx_payload[9], 0);
    send_packet('e', tx_payload, 11);
    return;
  }

  digitalWrite(LED_PIN, HIGH);
  memcpy(pcm_buf, &pl[15], 2 * n);

  int64_t t0 = esp_timer_get_time();
  // Convert int16 PCM [-32768, 32767] -> float [-1, 1]
  const float inv_scale = 1.0f / 32768.0f;
  for (uint16_t k = 0; k < n; k++) {
    time_buf[k] = (float)pcm_buf[k] * inv_scale;
  }

  dct2_ortho(time_buf, dct_buf, n);

  float distortion = 0.0f;
  uint8_t status = embed_bit_coeffs(dct_buf, idx_i, idx_j, bit, delta, max_dist, &distortion);

  uint16_t clip_count = 0;
  if (status == 0) {
    idct2_ortho(dct_buf, time_buf, n);
    for (uint16_t k = 0; k < n; k++) {
      float s = time_buf[k];
      if (s > 1.0f) {
        s = 1.0f;
        clip_count++;
      } else if (s < -1.0f) {
        s = -1.0f;
        clip_count++;
      }
      long q = lroundf(s * 32767.0f);
      if (q > 32767L) q = 32767L;
      if (q < -32768L) q = -32768L;
      pcm_buf[k] = (int16_t)q;
    }
  }
  uint32_t proc_us = (uint32_t)(esp_timer_get_time() - t0);
  digitalWrite(LED_PIN, LOW);

  tx_payload[0] = status;
  write_u32(&tx_payload[1], proc_us);
  write_f32(&tx_payload[5], distortion);
  write_u16(&tx_payload[9], clip_count);
  memcpy(&tx_payload[11], pcm_buf, 2 * n);
  send_packet('e', tx_payload, (uint16_t)(11 + 2 * n));
}

static void handle_extract(const uint8_t *pl, uint16_t len) {
  if (len < 6) return;
  uint16_t idx_i = read_u16(&pl[0]);
  uint16_t idx_j = read_u16(&pl[2]);
  uint16_t n = read_u16(&pl[4]);

  if (!is_valid_power_of_two_n(n) || len != 6 + 2 * n || idx_i >= n || idx_j >= n) {
    tx_payload[0] = 0;
    write_f32(&tx_payload[1], 0.0f);
    write_f32(&tx_payload[5], 0.0f);
    write_f32(&tx_payload[9], 0.0f);
    write_u32(&tx_payload[13], 0);
    send_packet('x', tx_payload, 17);
    return;
  }

  digitalWrite(LED_PIN, HIGH);
  memcpy(pcm_buf, &pl[6], 2 * n);

  int64_t t0 = esp_timer_get_time();
  const float inv_scale = 1.0f / 32768.0f;
  for (uint16_t k = 0; k < n; k++) {
    time_buf[k] = (float)pcm_buf[k] * inv_scale;
  }

  dct2_ortho(time_buf, dct_buf, n);

  float a = fabsf(dct_buf[idx_i]);
  float b = fabsf(dct_buf[idx_j]);
  uint8_t bit = (a > b) ? 1 : 0;
  float conf = fabsf(a - b);
  uint32_t proc_us = (uint32_t)(esp_timer_get_time() - t0);
  digitalWrite(LED_PIN, LOW);

  tx_payload[0] = bit;
  write_f32(&tx_payload[1], conf);
  write_f32(&tx_payload[5], a);
  write_f32(&tx_payload[9], b);
  write_u32(&tx_payload[13], proc_us);
  send_packet('x', tx_payload, 17);
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  Serial.setRxBufferSize(16384);
  Serial.begin(SERIAL_BAUD);
}

void loop() {
  // Hunt for sync marker 0xAA 0x55
  if (Serial.available() < 2) {
    delayMicroseconds(100);
    return;
  }

  int b0 = Serial.read();
  if (b0 != 0xAA) return;

  uint32_t t0 = millis();
  while (Serial.available() < 1) {
    if (millis() - t0 > 50) return;
  }
  int b1 = Serial.read();
  if (b1 != 0x55) return;

  uint8_t meta[3];
  if (!read_exact(meta, 3, 200)) return;
  uint8_t cmd = meta[0];
  uint16_t plen = (uint16_t)meta[1] | ((uint16_t)meta[2] << 8);
  if (plen > sizeof(rx_payload)) return;

  if (plen > 0 && !read_exact(rx_payload, plen, 1000)) return;

  uint8_t crc_bytes[2];
  if (!read_exact(crc_bytes, 2, 200)) return;
  uint16_t rx_crc = read_u16(crc_bytes);

  uint16_t calc_crc = 0xFFFF;
  calc_crc = crc16_update(calc_crc, meta, 3);
  if (plen > 0) calc_crc = crc16_update(calc_crc, rx_payload, plen);
  if (rx_crc != calc_crc) {
    // Drop corrupted packet silently; host retries on timeout
    return;
  }

  if (cmd == 'P') {
    handle_ping();
  } else if (cmd == 'E') {
    handle_embed(rx_payload, plen);
  } else if (cmd == 'X') {
    handle_extract(rx_payload, plen);
  }
}
