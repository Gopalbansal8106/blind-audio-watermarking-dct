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
#include <WiFi.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "esp_mac.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_wifi.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const uint32_t SERIAL_BAUD = 921600;
static const uint16_t MAX_N = 4096;
static const uint8_t LED_PIN = 2;  // Standard ESP32 DevKit onboard blue LED
static const float EPSILON = 1e-8f;
static const uint8_t FW_VERSION = 3;

// ESP-NOW RF parameters (v1.0 max packet = 250 bytes)
static const uint8_t RF_MAGIC_0 = 'W';
static const uint8_t RF_MAGIC_1 = 'N';
static const uint8_t PKT_DATA = 0x01;
static const uint8_t PKT_ACK = 0x02;
static const uint8_t PKT_BEACON = 0x04;
static const uint8_t PKT_SCAN_REQ = 0x05;
static const uint8_t PKT_REF_BITS = 0x06;
static const uint16_t REF_FRAME_SENTINEL = 0xFFFF;
static const uint16_t MAX_REF_BYTES = 192;  // up to 1536 encoded bits in one 250B ESP-NOW packet
static const uint8_t CHUNK_BYTES = 224;
static const uint8_t RX_SLOTS = 1;
static const uint8_t MAX_PEERS = 8;
static const uint8_t BROADCAST_MAC[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static const uint16_t PAYLOAD_BUF_LEN = 36 + MAX_N * 2;

// Dynamically allocated DSP & packet buffers (avoids static .bss dram0_0_seg overflow)
static float *fft_re = nullptr;
static float *fft_im = nullptr;
static float *dct_buf = nullptr;
static float *time_buf = nullptr;
static int16_t *pcm_buf = nullptr;
static uint8_t *rx_payload = nullptr;
static uint8_t *tx_payload = nullptr;

// ESP-NOW shared synchronization & frame assembly buffers
static portMUX_TYPE espnow_mux = portMUX_INITIALIZER_UNLOCKED;
static uint8_t my_sta_mac[6] = {0};

// TX tracking
static volatile bool tx_send_pending = false;
static volatile bool tx_send_ok = false;
static volatile bool tx_ack_ready = false;
static volatile uint16_t tx_wait_session = 0;
static volatile uint16_t tx_wait_frame = 0;
static volatile uint8_t tx_ack_status = 0;
static volatile uint64_t tx_ack_mask = 0;

// RX assembly + circular ready queue
struct RxFrameSlot {
  uint16_t session_id;
  uint16_t frame_idx;
  uint16_t total_frames;
  uint16_t n_samples;
  int8_t rssi;
  uint8_t meta_byte;
  uint8_t *data;
};

static volatile bool rx_enabled = false;
static uint8_t *rx_asm_buf = nullptr;
static bool rx_asm_active = false;
static uint16_t rx_asm_session = 0;
static uint16_t rx_asm_frame = 0;
static uint16_t rx_asm_total_frames = 0;
static uint16_t rx_asm_n_samples = 0;
static uint8_t rx_asm_total_chunks = 0;
static int8_t rx_asm_rssi = 0;
static uint8_t rx_asm_meta = 0;
static uint64_t rx_asm_mask = 0;

static RxFrameSlot rx_slots[RX_SLOTS];
static uint8_t rx_q_head = 0;
static uint8_t rx_q_tail = 0;
static uint8_t rx_q_count = 0;
static bool rx_has_last_done = false;
static uint16_t rx_last_done_session = 0;
static uint16_t rx_last_done_frame = 0;

// Separate ESP-NOW reference/encoded bits storage for post-decode verification
static volatile bool rx_ref_valid = false;
static uint16_t rx_ref_session = 0;
static uint16_t rx_ref_orig_bits = 0;
static uint16_t rx_ref_enc_bits = 0;
static uint8_t rx_ref_bytes[MAX_REF_BYTES];

// Deferred replies executed cleanly outside Wi-Fi ISR/callback context
static volatile bool pending_ack_req = false;
static uint8_t pending_ack_mac[6] = {0};
static uint8_t pending_ack_status = 0;
static uint16_t pending_ack_session = 0;
static uint16_t pending_ack_frame = 0;
static uint64_t pending_ack_mask = 0;
static volatile bool pending_beacon_reply = false;
static uint32_t last_beacon_ms = 0;

// Peer discovery cache
struct DiscoveredPeer {
  bool valid;
  uint8_t mac[6];
  int8_t rssi;
  uint8_t rx_ready;
  uint32_t last_seen_ms;
};
static DiscoveredPeer peer_cache[MAX_PEERS];

// Indicator LED state (GPIO 2 / onboard LED):
// - Sender TX LED stays ON across frames 0..total_frames-1 while transmitting, then turns OFF
// - Receiver RX LED turns ON once the complete transmission arrives and stays ON until reset/next RX
static volatile bool tx_session_led = false;
static uint32_t tx_session_led_ms = 0;
static volatile bool rx_complete_led = false;

static inline void update_led_output() {
  digitalWrite(LED_PIN, (tx_session_led || rx_complete_led) ? HIGH : LOW);
}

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

static inline uint64_t read_u64(const uint8_t *p) {
  uint64_t v = 0;
  for (uint8_t b = 0; b < 8; b++) {
    v |= ((uint64_t)p[b]) << (8 * b);
  }
  return v;
}

static inline void write_u64(uint8_t *p, uint64_t v) {
  for (uint8_t b = 0; b < 8; b++) {
    p[b] = (uint8_t)((v >> (8 * b)) & 0xFF);
  }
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
// ESP-NOW Wireless Transport Helpers
// ---------------------------------------------------------------------------
static inline uint64_t full_chunk_mask(uint8_t total_chunks) {
  if (total_chunks == 0) return 0ULL;
  if (total_chunks >= 64) return ~0ULL;
  return (1ULL << total_chunks) - 1ULL;
}

static bool ensure_espnow_peer(const uint8_t *mac) {
  if (esp_now_is_peer_exist(mac)) return true;
  esp_now_peer_info_t info;
  memset(&info, 0, sizeof(info));
  memcpy(info.peer_addr, mac, 6);
  info.channel = 1;
  info.ifidx = WIFI_IF_STA;
  info.encrypt = false;
  esp_err_t err = esp_now_add_peer(&info);
  if (err == ESP_ERR_ESPNOW_FULL) {
    esp_now_peer_info_t existing;
    for (bool ok = (esp_now_fetch_peer(true, &existing) == ESP_OK); ok;
         ok = (esp_now_fetch_peer(false, &existing) == ESP_OK)) {
      if (memcmp(existing.peer_addr, BROADCAST_MAC, 6) != 0) {
        esp_now_del_peer(existing.peer_addr);
        break;
      }
    }
    err = esp_now_add_peer(&info);
  }
  return (err == ESP_OK || err == ESP_ERR_ESPNOW_EXIST);
}

static void on_espnow_sent(const esp_now_send_info_t *tx_info, esp_now_send_status_t status) {
  (void)tx_info;
  portENTER_CRITICAL(&espnow_mux);
  tx_send_ok = (status == ESP_NOW_SEND_SUCCESS);
  tx_send_pending = false;
  portEXIT_CRITICAL(&espnow_mux);
}

static void on_espnow_recv(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
  if (!info || !data || len < 4) return;
  if (data[0] != RF_MAGIC_0 || data[1] != RF_MAGIC_1) return;

  uint8_t pkt_type = data[2];
  int8_t rssi = info->rx_ctrl ? (int8_t)info->rx_ctrl->rssi : -60;
  const uint8_t *src_mac = info->src_addr;

  portENTER_CRITICAL(&espnow_mux);

  if (pkt_type == PKT_BEACON && len >= 16) {
    const uint8_t *bmac = &data[4];
    int slot = -1;
    int empty_slot = -1;
    uint32_t oldest_ms = UINT32_MAX;
    int oldest_idx = 0;
    for (int k = 0; k < MAX_PEERS; k++) {
      if (peer_cache[k].valid && memcmp(peer_cache[k].mac, bmac, 6) == 0) {
        slot = k;
        break;
      }
      if (!peer_cache[k].valid && empty_slot < 0) empty_slot = k;
      if (peer_cache[k].valid && peer_cache[k].last_seen_ms < oldest_ms) {
        oldest_ms = peer_cache[k].last_seen_ms;
        oldest_idx = k;
      }
    }
    if (slot < 0) slot = (empty_slot >= 0) ? empty_slot : oldest_idx;
    peer_cache[slot].valid = true;
    memcpy(peer_cache[slot].mac, bmac, 6);
    peer_cache[slot].rssi = rssi;
    peer_cache[slot].rx_ready = data[3];
    peer_cache[slot].last_seen_ms = millis();
  } else if (pkt_type == PKT_SCAN_REQ) {
    pending_beacon_reply = true;
  } else if (pkt_type == PKT_ACK && len >= 18) {
    uint16_t sid = read_u16(&data[4]);
    uint16_t fidx = read_u16(&data[6]);
    if (sid == tx_wait_session && fidx == tx_wait_frame) {
      tx_ack_status = data[3];
      tx_ack_mask = read_u64(&data[10]);
      tx_ack_ready = true;
    }
  } else if (pkt_type == PKT_REF_BITS && len >= 10) {
    if (rx_enabled) {
      uint16_t sid = read_u16(&data[4]);
      uint16_t orig_n = read_u16(&data[6]);
      uint16_t enc_n = read_u16(&data[8]);
      size_t blen = (size_t)((enc_n + 7) / 8);
      if (enc_n > 0 && blen <= MAX_REF_BYTES && len == (int)(10 + blen)) {
        rx_ref_valid = true;
        rx_ref_session = sid;
        rx_ref_orig_bits = orig_n;
        rx_ref_enc_bits = enc_n;
        memcpy(rx_ref_bytes, &data[10], blen);
        memcpy(pending_ack_mac, src_mac, 6);
        pending_ack_session = sid;
        pending_ack_frame = REF_FRAME_SENTINEL;
        pending_ack_status = 0;
        pending_ack_mask = 1ULL;
        pending_ack_req = true;
      }
    }
  } else if (pkt_type == PKT_DATA && len >= 16) {
    if (rx_enabled) {
      uint8_t flags = data[3];
      uint16_t sid = read_u16(&data[4]);
      uint16_t fidx = read_u16(&data[6]);
      uint16_t tot_frames = read_u16(&data[8]);
      uint16_t n_samp = read_u16(&data[10]);
      uint8_t cidx = data[12];
      uint8_t tot_chunks = data[13];
      uint8_t plen = data[14];
      size_t offset = (size_t)cidx * CHUNK_BYTES;

      if (is_valid_power_of_two_n(n_samp) && tot_chunks > 0 && tot_chunks <= 37 &&
          cidx < tot_chunks && len == 16 + plen && offset + plen <= (size_t)(2 * n_samp)) {
        bool already_done = (rx_has_last_done && rx_last_done_session == sid && rx_last_done_frame == fidx);
        if (!already_done) {
          for (uint8_t q = 0; q < rx_q_count; q++) {
            uint8_t idx = (uint8_t)((rx_q_head + q) % RX_SLOTS);
            if (rx_slots[idx].session_id == sid && rx_slots[idx].frame_idx == fidx) {
              already_done = true;
              break;
            }
          }
        }

        if (already_done) {
          memcpy(pending_ack_mac, src_mac, 6);
          pending_ack_session = sid;
          pending_ack_frame = fidx;
          pending_ack_status = 0;
          pending_ack_mask = full_chunk_mask(tot_chunks);
          pending_ack_req = true;
        } else {
          if (!rx_asm_active || rx_asm_session != sid || rx_asm_frame != fidx) {
            if (fidx == 0 && (!rx_has_last_done || rx_last_done_session != sid)) {
              rx_complete_led = false;
            }
            rx_asm_active = true;
            rx_asm_session = sid;
            rx_asm_frame = fidx;
            rx_asm_total_frames = tot_frames;
            rx_asm_n_samples = n_samp;
            rx_asm_total_chunks = tot_chunks;
            rx_asm_mask = 0;
          }
          memcpy(&rx_asm_buf[offset], &data[16], plen);
          rx_asm_mask |= (1ULL << cidx);
          rx_asm_rssi = rssi;
          rx_asm_meta = data[15];

          uint64_t fmask = full_chunk_mask(tot_chunks);
          if (rx_asm_mask == fmask) {
            if (rx_q_count < RX_SLOTS) {
              RxFrameSlot &slot = rx_slots[rx_q_tail];
              slot.session_id = sid;
              slot.frame_idx = fidx;
              slot.total_frames = tot_frames;
              slot.n_samples = n_samp;
              slot.rssi = rssi;
              slot.meta_byte = rx_asm_meta;
              memcpy(slot.data, rx_asm_buf, 2 * n_samp);
              rx_q_tail = (uint8_t)((rx_q_tail + 1) % RX_SLOTS);
              rx_q_count++;
              rx_asm_active = false;
              rx_has_last_done = true;
              rx_last_done_session = sid;
              rx_last_done_frame = fidx;
              if (tot_frames > 0 && (fidx + 1) >= tot_frames) {
                rx_complete_led = true;
              }
              memcpy(pending_ack_mac, src_mac, 6);
              pending_ack_session = sid;
              pending_ack_frame = fidx;
              pending_ack_status = 0;
              pending_ack_mask = fmask;
              pending_ack_req = true;
            } else {
              memcpy(pending_ack_mac, src_mac, 6);
              pending_ack_session = sid;
              pending_ack_frame = fidx;
              pending_ack_status = 2;  // RX USB queue temporarily full
              pending_ack_mask = rx_asm_mask;
              pending_ack_req = true;
            }
          } else if (flags & 0x80) {
            memcpy(pending_ack_mac, src_mac, 6);
            pending_ack_session = sid;
            pending_ack_frame = fidx;
            pending_ack_status = 1;  // partial chunks missing
            pending_ack_mask = rx_asm_mask;
            pending_ack_req = true;
          }
        }
      }
    }
  }

  portEXIT_CRITICAL(&espnow_mux);
}

static bool send_rf_blocking(const uint8_t *mac, const uint8_t *pkt, size_t len, uint32_t timeout_ms) {
  portENTER_CRITICAL(&espnow_mux);
  tx_send_pending = true;
  tx_send_ok = false;
  portEXIT_CRITICAL(&espnow_mux);

  esp_err_t err = esp_now_send(mac, pkt, len);
  if (err != ESP_OK) {
    portENTER_CRITICAL(&espnow_mux);
    tx_send_pending = false;
    portEXIT_CRITICAL(&espnow_mux);
    return false;
  }

  uint32_t t0 = millis();
  while (millis() - t0 < timeout_ms) {
    bool pending;
    portENTER_CRITICAL(&espnow_mux);
    pending = tx_send_pending;
    portEXIT_CRITICAL(&espnow_mux);
    if (!pending) return true;
    delayMicroseconds(50);
  }
  return false;
}

static void send_beacon_now() {
  uint8_t pkt[16];
  uint8_t free_slots;
  uint8_t en;
  portENTER_CRITICAL(&espnow_mux);
  free_slots = (uint8_t)(RX_SLOTS - rx_q_count);
  en = rx_enabled ? 1 : 0;
  portEXIT_CRITICAL(&espnow_mux);

  pkt[0] = RF_MAGIC_0;
  pkt[1] = RF_MAGIC_1;
  pkt[2] = PKT_BEACON;
  pkt[3] = en;
  memcpy(&pkt[4], my_sta_mac, 6);
  pkt[10] = FW_VERSION;
  pkt[11] = free_slots;
  write_u32(&pkt[12], millis());
  send_rf_blocking(BROADCAST_MAC, pkt, sizeof(pkt), 15);
}

static void service_espnow_background() {
  bool do_ack = false;
  uint8_t mac[6];
  uint8_t st = 0;
  uint16_t sid = 0;
  uint16_t fidx = 0;
  uint64_t mask = 0;
  bool do_beacon = false;

  portENTER_CRITICAL(&espnow_mux);
  if (pending_ack_req) {
    do_ack = true;
    memcpy(mac, pending_ack_mac, 6);
    st = pending_ack_status;
    sid = pending_ack_session;
    fidx = pending_ack_frame;
    mask = pending_ack_mask;
    pending_ack_req = false;
  }
  if (pending_beacon_reply) {
    do_beacon = true;
    pending_beacon_reply = false;
  }
  portEXIT_CRITICAL(&espnow_mux);

  if (do_ack) {
    ensure_espnow_peer(mac);
    uint8_t ack_pkt[18];
    ack_pkt[0] = RF_MAGIC_0;
    ack_pkt[1] = RF_MAGIC_1;
    ack_pkt[2] = PKT_ACK;
    ack_pkt[3] = st;
    write_u16(&ack_pkt[4], sid);
    write_u16(&ack_pkt[6], fidx);
    write_u16(&ack_pkt[8], 0);
    write_u64(&ack_pkt[10], mask);
    send_rf_blocking(mac, ack_pkt, sizeof(ack_pkt), 15);
  }

  uint32_t now = millis();
  if (do_beacon || (rx_enabled && (now - last_beacon_ms >= 500))) {
    last_beacon_ms = now;
    send_beacon_now();
  }
  if (tx_session_led && (now - tx_session_led_ms >= 3000)) {
    tx_session_led = false;
  }
  update_led_output();
}

static void init_espnow() {
  WiFi.mode(WIFI_STA);
  WiFi.disconnect(false, true);
  esp_wifi_set_ps(WIFI_PS_NONE);
  esp_wifi_set_channel(1, WIFI_SECOND_CHAN_NONE);
  esp_read_mac(my_sta_mac, ESP_MAC_WIFI_STA);
  memset(peer_cache, 0, sizeof(peer_cache));

  if (esp_now_init() == ESP_OK) {
    esp_now_register_send_cb(on_espnow_sent);
    esp_now_register_recv_cb(on_espnow_recv);
    ensure_espnow_peer(BROADCAST_MAC);
  }
}

// ---------------------------------------------------------------------------
// Shared On-Chip Embed Routine (Operates on pcm_buf)
// ---------------------------------------------------------------------------
static uint8_t run_embed_on_pcm_buf(
    uint16_t idx_i,
    uint16_t idx_j,
    uint8_t bit,
    float delta,
    float max_dist,
    uint16_t n,
    float *out_distortion,
    uint16_t *out_clip_count,
    uint32_t *out_proc_us) {
  int64_t t0 = esp_timer_get_time();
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
  *out_distortion = distortion;
  *out_clip_count = clip_count;
  *out_proc_us = (uint32_t)(esp_timer_get_time() - t0);
  return status;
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

  float distortion = 0.0f;
  uint16_t clip_count = 0;
  uint32_t proc_us = 0;
  uint8_t status = run_embed_on_pcm_buf(
      idx_i, idx_j, bit, delta, max_dist, n, &distortion, &clip_count, &proc_us);
  update_led_output();

  tx_payload[0] = status;
  write_u32(&tx_payload[1], proc_us);
  write_f32(&tx_payload[5], distortion);
  write_u16(&tx_payload[9], clip_count);
  memcpy(&tx_payload[11], pcm_buf, 2 * n);
  send_packet('e', tx_payload, (uint16_t)(11 + 2 * n));
}

static void handle_discover(const uint8_t *pl, uint16_t len) {
  uint16_t scan_ms = (len >= 1 && pl[0] > 0) ? (uint16_t)pl[0] * 100 : 400;
  uint8_t scan_pkt[4] = {RF_MAGIC_0, RF_MAGIC_1, PKT_SCAN_REQ, 0};
  send_rf_blocking(BROADCAST_MAC, scan_pkt, sizeof(scan_pkt), 15);

  uint32_t t0 = millis();
  while (millis() - t0 < scan_ms) {
    service_espnow_background();
    delay(5);
  }

  uint32_t now = millis();
  uint8_t count = 0;
  uint16_t out_off = 1;
  portENTER_CRITICAL(&espnow_mux);
  for (int k = 0; k < MAX_PEERS; k++) {
    if (!peer_cache[k].valid) continue;
    uint32_t age = now - peer_cache[k].last_seen_ms;
    if (age > 15000) continue;
    memcpy(&tx_payload[out_off], peer_cache[k].mac, 6);
    tx_payload[out_off + 6] = (uint8_t)peer_cache[k].rssi;
    tx_payload[out_off + 7] = peer_cache[k].rx_ready;
    write_u16(&tx_payload[out_off + 8], (uint16_t)(age > 65535 ? 65535 : age));
    out_off += 10;
    count++;
  }
  portEXIT_CRITICAL(&espnow_mux);
  tx_payload[0] = count;
  send_packet('d', tx_payload, out_off);
}

static void handle_rx_mode(const uint8_t *pl, uint16_t len) {
  bool enable = (len >= 1 && pl[0] != 0);
  uint8_t qcount = 0;

  portENTER_CRITICAL(&espnow_mux);
  rx_enabled = enable;
  if (enable) {
    rx_asm_active = false;
    rx_asm_mask = 0;
    rx_q_head = 0;
    rx_q_tail = 0;
    rx_q_count = 0;
    rx_has_last_done = false;
    rx_ref_valid = false;
    pending_ack_req = false;
    rx_complete_led = false;
    tx_session_led = false;
  }
  qcount = rx_q_count;
  portEXIT_CRITICAL(&espnow_mux);

  update_led_output();

  if (enable) {
    send_beacon_now();
    last_beacon_ms = millis();
  }

  tx_payload[0] = enable ? 1 : 0;
  memcpy(&tx_payload[1], my_sta_mac, 6);
  tx_payload[7] = qcount;
  send_packet('r', tx_payload, 8);
}

static void handle_fetch_rx_frame() {
  uint8_t has_frame = 0;
  uint16_t sid = 0;
  uint16_t fidx = 0;
  uint16_t tot_frames = 0;
  int8_t rssi = 0;
  uint8_t meta_byte = 0;
  uint16_t n = 0;
  uint8_t rem = 0;

  portENTER_CRITICAL(&espnow_mux);
  if (rx_q_count > 0) {
    RxFrameSlot &slot = rx_slots[rx_q_head];
    has_frame = 1;
    sid = slot.session_id;
    fidx = slot.frame_idx;
    tot_frames = slot.total_frames;
    rssi = slot.rssi;
    meta_byte = slot.meta_byte;
    n = slot.n_samples;
    memcpy(&tx_payload[11], slot.data, 2 * n);
    rx_q_head = (uint8_t)((rx_q_head + 1) % RX_SLOTS);
    rx_q_count--;
    rem = rx_q_count;
  }
  portEXIT_CRITICAL(&espnow_mux);

  if (!has_frame) {
    tx_payload[0] = 0;
    tx_payload[1] = rem;
    send_packet('f', tx_payload, 2);
    return;
  }

  tx_payload[0] = 1;
  write_u16(&tx_payload[1], sid);
  write_u16(&tx_payload[3], fidx);
  write_u16(&tx_payload[5], tot_frames);
  tx_payload[7] = (uint8_t)rssi;
  write_u16(&tx_payload[8], n);
  tx_payload[10] = meta_byte;
  send_packet('f', tx_payload, (uint16_t)(11 + 2 * n));
  update_led_output();
}

static void handle_fetch_rx_ref_bits() {
  bool has_ref = false;
  uint16_t sid = 0;
  uint16_t orig_n = 0;
  uint16_t enc_n = 0;
  size_t blen = 0;

  portENTER_CRITICAL(&espnow_mux);
  if (rx_ref_valid) {
    has_ref = true;
    sid = rx_ref_session;
    orig_n = rx_ref_orig_bits;
    enc_n = rx_ref_enc_bits;
    blen = (size_t)((enc_n + 7) / 8);
    if (blen > MAX_REF_BYTES) blen = MAX_REF_BYTES;
    memcpy(&tx_payload[7], rx_ref_bytes, blen);
    rx_ref_valid = false;
  }
  portEXIT_CRITICAL(&espnow_mux);

  if (!has_ref) {
    tx_payload[0] = 0;
    send_packet('g', tx_payload, 1);
    return;
  }

  tx_payload[0] = 1;
  write_u16(&tx_payload[1], sid);
  write_u16(&tx_payload[3], orig_n);
  write_u16(&tx_payload[5], enc_n);
  send_packet('g', tx_payload, (uint16_t)(7 + blen));
}

static void handle_wireless_send_ref_bits(const uint8_t *pl, uint16_t len) {
  if (len < 12) return;
  const uint8_t *peer_mac = &pl[0];
  uint16_t sid = read_u16(&pl[6]);
  uint16_t orig_n = read_u16(&pl[8]);
  uint16_t enc_n = read_u16(&pl[10]);
  size_t blen = (size_t)((enc_n + 7) / 8);

  if (enc_n == 0 || blen > MAX_REF_BYTES || len != (uint16_t)(12 + blen)) {
    tx_payload[0] = 2;  // bad args
    write_u32(&tx_payload[1], 0);
    tx_payload[5] = 0;
    send_packet('b', tx_payload, 6);
    return;
  }

  ensure_espnow_peer(peer_mac);
  uint8_t rf_pkt[10 + MAX_REF_BYTES];
  rf_pkt[0] = RF_MAGIC_0;
  rf_pkt[1] = RF_MAGIC_1;
  rf_pkt[2] = PKT_REF_BITS;
  rf_pkt[3] = 0x00;
  write_u16(&rf_pkt[4], sid);
  write_u16(&rf_pkt[6], orig_n);
  write_u16(&rf_pkt[8], enc_n);
  memcpy(&rf_pkt[10], &pl[12], blen);

  uint8_t retries = 0;
  bool rf_done = false;
  int64_t rf_t0 = esp_timer_get_time();

  for (uint8_t round = 0; round < 10 && !rf_done; round++) {
    portENTER_CRITICAL(&espnow_mux);
    tx_wait_session = sid;
    tx_wait_frame = REF_FRAME_SENTINEL;
    tx_ack_ready = false;
    tx_ack_status = 0;
    tx_ack_mask = 0;
    portEXIT_CRITICAL(&espnow_mux);

    send_rf_blocking(peer_mac, rf_pkt, 10 + blen, 20);

    uint32_t wait_t0 = millis();
    bool got_ack = false;
    while (millis() - wait_t0 < 90) {
      portENTER_CRITICAL(&espnow_mux);
      got_ack = tx_ack_ready;
      portEXIT_CRITICAL(&espnow_mux);
      if (got_ack) break;
      delayMicroseconds(100);
    }
    if (got_ack) {
      rf_done = true;
      break;
    }
    retries++;
  }

  uint32_t rf_us = (uint32_t)(esp_timer_get_time() - rf_t0);
  tx_payload[0] = rf_done ? 0 : 3;
  write_u32(&tx_payload[1], rf_us);
  tx_payload[5] = retries;
  send_packet('b', tx_payload, 6);
}

static void handle_wireless_send(const uint8_t *pl, uint16_t len) {
  if (len < 28) return;
  const uint8_t *peer_mac = &pl[0];
  uint16_t sid = read_u16(&pl[6]);
  uint16_t fidx = read_u16(&pl[8]);
  uint16_t tot_frames = read_u16(&pl[10]);
  uint8_t flags = pl[12];
  uint16_t idx_i = read_u16(&pl[13]);
  uint16_t idx_j = read_u16(&pl[15]);
  uint8_t bit = pl[17];
  float delta = read_f32(&pl[18]);
  float max_dist = read_f32(&pl[22]);
  uint16_t n = read_u16(&pl[26]);

  bool do_embed = (flags & 0x01) != 0;
  bool echo_pcm = (flags & 0x02) != 0;

  if (!is_valid_power_of_two_n(n) || len != 28 + 2 * n ||
      (do_embed && (idx_i >= n || idx_j >= n || bit > 1))) {
    tx_payload[0] = 2;  // bad args
    write_u32(&tx_payload[1], 0);
    write_u32(&tx_payload[5], 0);
    tx_payload[9] = 0;
    write_u16(&tx_payload[10], 0);
    write_f32(&tx_payload[12], 0.0f);
    write_u16(&tx_payload[16], 0);
    tx_payload[18] = 0;
    send_packet('w', tx_payload, 19);
    return;
  }

  tx_session_led = true;
  tx_session_led_ms = millis();
  rx_complete_led = false;
  update_led_output();
  memcpy(pcm_buf, &pl[28], 2 * n);

  float distortion = 0.0f;
  uint16_t clip_count = 0;
  uint32_t dsp_us = 0;
  uint8_t embedded = 0;
  if (do_embed) {
    uint8_t emb_st = run_embed_on_pcm_buf(
        idx_i, idx_j, bit, delta, max_dist, n, &distortion, &clip_count, &dsp_us);
    embedded = (emb_st == 0) ? 1 : 0;
  }

  ensure_espnow_peer(peer_mac);
  const uint8_t *raw_pcm = (const uint8_t *)pcm_buf;
  size_t total_bytes = (size_t)2 * n;
  uint8_t total_chunks = (uint8_t)((total_bytes + CHUNK_BYTES - 1) / CHUNK_BYTES);
  uint64_t fmask = full_chunk_mask(total_chunks);
  uint64_t acked_mask = 0;
  uint8_t retries = 0;
  uint16_t pkts_sent = 0;
  bool rf_done = false;

  int64_t rf_t0 = esp_timer_get_time();
  uint8_t rf_pkt[16 + CHUNK_BYTES];

  for (uint8_t round = 0; round < 10 && !rf_done; round++) {
    int last_missing = -1;
    for (int c = (int)total_chunks - 1; c >= 0; c--) {
      if ((acked_mask & (1ULL << c)) == 0) {
        last_missing = c;
        break;
      }
    }
    if (last_missing < 0) {
      rf_done = true;
      break;
    }

    portENTER_CRITICAL(&espnow_mux);
    tx_wait_session = sid;
    tx_wait_frame = fidx;
    tx_ack_ready = false;
    tx_ack_status = 0;
    tx_ack_mask = 0;
    portEXIT_CRITICAL(&espnow_mux);

    for (uint8_t c = 0; c < total_chunks; c++) {
      if ((acked_mask & (1ULL << c)) != 0) continue;
      size_t off = (size_t)c * CHUNK_BYTES;
      uint8_t plen = (uint8_t)min((size_t)CHUNK_BYTES, total_bytes - off);
      rf_pkt[0] = RF_MAGIC_0;
      rf_pkt[1] = RF_MAGIC_1;
      rf_pkt[2] = PKT_DATA;
      rf_pkt[3] = (c == (uint8_t)last_missing) ? 0x80 : 0x00;
      write_u16(&rf_pkt[4], sid);
      write_u16(&rf_pkt[6], fidx);
      write_u16(&rf_pkt[8], tot_frames);
      write_u16(&rf_pkt[10], n);
      rf_pkt[12] = c;
      rf_pkt[13] = total_chunks;
      rf_pkt[14] = plen;
      rf_pkt[15] = (uint8_t)((flags >> 2) & 0x3F);
      memcpy(&rf_pkt[16], &raw_pcm[off], plen);
      send_rf_blocking(peer_mac, rf_pkt, (size_t)(16 + plen), 20);
      pkts_sent++;
    }

    uint32_t wait_t0 = millis();
    bool got_ack = false;
    while (millis() - wait_t0 < 90) {
      portENTER_CRITICAL(&espnow_mux);
      got_ack = tx_ack_ready;
      portEXIT_CRITICAL(&espnow_mux);
      if (got_ack) break;
      delayMicroseconds(100);
    }

    if (got_ack) {
      uint8_t ast;
      uint64_t amask;
      portENTER_CRITICAL(&espnow_mux);
      ast = tx_ack_status;
      amask = tx_ack_mask;
      portEXIT_CRITICAL(&espnow_mux);

      if (ast == 0 || amask == fmask) {
        rf_done = true;
        break;
      } else if (ast == 2) {
        // RX queue full while PC #2 pops over USB; pause briefly then re-probe last chunk
        delay(10);
        retries++;
      } else {
        acked_mask |= amask;
        retries++;
      }
    } else {
      retries++;
    }
  }

  uint32_t rf_us = (uint32_t)(esp_timer_get_time() - rf_t0);
  if (!rf_done || (fidx + 1) >= tot_frames) {
    tx_session_led = false;
  }
  update_led_output();

  tx_payload[0] = rf_done ? 0 : 3;  // 0=OK, 3=wireless ACK timeout
  write_u32(&tx_payload[1], dsp_us);
  write_u32(&tx_payload[5], rf_us);
  tx_payload[9] = retries;
  write_u16(&tx_payload[10], pkts_sent);
  write_f32(&tx_payload[12], distortion);
  write_u16(&tx_payload[16], clip_count);
  tx_payload[18] = embedded;
  uint16_t out_len = 19;
  if (echo_pcm) {
    memcpy(&tx_payload[19], pcm_buf, 2 * n);
    out_len = (uint16_t)(19 + 2 * n);
  }
  send_packet('w', tx_payload, out_len);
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
  update_led_output();

  tx_payload[0] = bit;
  write_f32(&tx_payload[1], conf);
  write_f32(&tx_payload[5], a);
  write_f32(&tx_payload[9], b);
  write_u32(&tx_payload[13], proc_us);
  send_packet('x', tx_payload, 17);
}

static bool alloc_buffers() {
  fft_re = (float *)malloc(sizeof(float) * MAX_N);
  fft_im = (float *)malloc(sizeof(float) * MAX_N);
  dct_buf = (float *)malloc(sizeof(float) * MAX_N);
  time_buf = (float *)malloc(sizeof(float) * MAX_N);
  pcm_buf = (int16_t *)malloc(sizeof(int16_t) * MAX_N);
  rx_payload = (uint8_t *)malloc(PAYLOAD_BUF_LEN);
  tx_payload = (uint8_t *)malloc(PAYLOAD_BUF_LEN);
  rx_asm_buf = (uint8_t *)malloc(MAX_N * 2);
  bool slots_ok = true;
  for (uint8_t i = 0; i < RX_SLOTS; i++) {
    rx_slots[i].data = (uint8_t *)malloc(MAX_N * 2);
    if (!rx_slots[i].data) slots_ok = false;
  }
  return fft_re && fft_im && dct_buf && time_buf && pcm_buf &&
         rx_payload && tx_payload && rx_asm_buf && slots_ok;
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  alloc_buffers();
  Serial.setRxBufferSize(16384);
  Serial.begin(SERIAL_BAUD);
  init_espnow();
}

void loop() {
  service_espnow_background();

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
  if (plen > PAYLOAD_BUF_LEN) return;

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
  } else if (cmd == 'D') {
    handle_discover(rx_payload, plen);
  } else if (cmd == 'R') {
    handle_rx_mode(rx_payload, plen);
  } else if (cmd == 'F') {
    handle_fetch_rx_frame();
  } else if (cmd == 'G') {
    handle_fetch_rx_ref_bits();
  } else if (cmd == 'B') {
    handle_wireless_send_ref_bits(rx_payload, plen);
  } else if (cmd == 'W') {
    handle_wireless_send(rx_payload, plen);
  }
}
