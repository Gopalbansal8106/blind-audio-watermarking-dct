/**
 * dashboard.js — Frontend DSP Workbench, 2-PC Wi-Fi Transfer & Mic Controller
 */

let activeFrameIndex = 0;
let bitCardsData = [];
let dctChart = null;
let encoderHasRun = false;

// Machine Role & 2-PC Connection State
let currentRole = "test"; // 'sender' | 'receiver' | 'test'
let localPort = "5000";

// PC #2 Blind Decoder State
let decActiveFrameIndex = 0;
let decDctChart = null;
let decBitCardsData = [];
let lastSeenEventCounter = 0;
let lastSeenPairCounter = 0;
let pollTimer = null;

// Microphone Web Audio State
let audioCtx = null;
let micStream = null;
let micSource = null;
let analyserNode = null;
let scriptNode = null;
let isMicRunning = false;
let isMicRecording = false;
let recordedChunks = [];
let recordSampleRate = 44100;

let currentSystemMode = "python"; // 'python' | 'esp32_espnow'
let currentDecEngine = "python"; // 'python' | 'esp32'

const ATTACK_PRESETS = {
  "none": { type: "none", params: {} },
  "awgn_30": { type: "awgn", params: { snr_db: 30 } },
  "awgn_20": { type: "awgn", params: { snr_db: 20 } },
  "gain_-3": { type: "gain", params: { gain_db: -3 } },
  "resample_22050": { type: "resample", params: { target_sr: 22050 } },
};
let activeAttackKey = "none";

function syncStickyAttackControls(key) {
  activeAttackKey = ATTACK_PRESETS[key] ? key : "none";
  localStorage.setItem("wm_sticky_attack", activeAttackKey);

  const sel = document.getElementById("selectTopAttack");
  if (sel) sel.value = activeAttackKey;

  document.querySelectorAll(".attack-btn").forEach((b) => b.classList.remove("active"));
  const btn = document.getElementById(`attackBtn_${activeAttackKey}`);
  if (btn) btn.classList.add("active");

  const useAtk = activeAttackKey !== "none";
  const chkWifi = document.getElementById("chkSendAttacked");
  const chkEsp = document.getElementById("chkSendAttackedEsp");
  if (chkWifi) chkWifi.checked = useAtk;
  if (chkEsp) chkEsp.checked = useAtk;
}

function onTopAttackChange(key) {
  setStickyAttack(key, true);
}

async function setStickyAttack(key, applyNow = true) {
  syncStickyAttackControls(key);
  if (!applyNow) return;
  const preset = ATTACK_PRESETS[activeAttackKey] || ATTACK_PRESETS["none"];
  const btn = document.getElementById(`attackBtn_${activeAttackKey}`);
  await applyAttack(preset.type, preset.params, btn);
}

document.addEventListener("DOMContentLoaded", () => {
  loadNetworkInfo();
  loadPresets();
  refreshEsp32Ports();
  initDctChart();
  initDecoderDctChart();
  initSocketListener();

  const savedAttack = localStorage.getItem("wm_sticky_attack") || "none";
  syncStickyAttackControls(savedAttack);

  const savedPeer = localStorage.getItem("wm_peer_url");
  if (savedPeer) {
    document.getElementById("inputPeerUrl").value = savedPeer;
  }
  const savedEspMac = localStorage.getItem("wm_esp_peer_mac");
  if (savedEspMac) {
    document.getElementById("inputEspPeerMac").value = savedEspMac;
  }
  const savedMode = localStorage.getItem("wm_system_mode");
  if (savedMode === "esp32_espnow" && savedEspMac) {
    setSystemMode("esp32_espnow");
  } else {
    setSystemMode("python");
  }
  const savedDecMode = localStorage.getItem("wm_dec_engine");
  setDecEngine(savedDecMode === "esp32" ? "esp32" : "python");
  refreshEspRxStatus();

  const urlParams = new URLSearchParams(window.location.search);
  const queryRole = urlParams.get("role");
  const savedRole = localStorage.getItem("wm_role_mode");
  const initialRole = ["sender", "receiver", "test"].includes(queryRole)
    ? queryRole
    : ["sender", "receiver", "test"].includes(savedRole)
    ? savedRole
    : "test";

  setRoleMode(initialRole);
  checkReceivedLatest();
});

function setRoleMode(role) {
  currentRole = role;
  localStorage.setItem("wm_role_mode", role);

  document.getElementById("roleBtnSender").classList.toggle("active", role === "sender");
  document.getElementById("roleBtnReceiver").classList.toggle("active", role === "receiver");
  document.getElementById("roleBtnTest").classList.toggle("active", role === "test");

  const tabWb = document.getElementById("tabWorkbench");
  const tabDec = document.getElementById("tabDecoder");
  const tabMic = document.getElementById("tabMic");
  const loopbackBtn = document.getElementById("btnUseLoopback");
  const desc = document.getElementById("roleDesc");

  if (role === "sender") {
    desc.innerText = "Sender Mode (PC #1): Encode watermark locally and send to Receiver PC over Wi-Fi.";
    tabWb.style.display = "flex";
    tabMic.style.display = "flex";
    tabDec.style.display = "none";
    if (loopbackBtn) loopbackBtn.style.display = "none";
    if (document.getElementById("viewDecoder").style.display !== "none" ||
        (document.getElementById("viewWorkbench").style.display === "none" && document.getElementById("viewMic").style.display === "none")) {
      switchTab("workbench");
    }
    if (!encoderHasRun) {
      encoderHasRun = true;
      runPipeline();
    }
  } else if (role === "receiver") {
    desc.innerText = "Receiver Mode (PC #2): Blind Decoder only — zero access to original audio or encoder.";
    tabWb.style.display = "none";
    tabMic.style.display = "none";
    tabDec.style.display = "flex";
    if (loopbackBtn) loopbackBtn.style.display = "none";
    switchTab("decoder");
  } else {
    desc.innerText = "Test Mode (Same PC): Both Sender & Receiver on one machine via local loopback.";
    tabWb.style.display = "flex";
    tabMic.style.display = "flex";
    tabDec.style.display = "flex";
    if (loopbackBtn) loopbackBtn.style.display = "inline-flex";
    if (!encoderHasRun) {
      encoderHasRun = true;
      runPipeline();
    }
  }
}

async function loadNetworkInfo() {
  try {
    const res = await fetch("/api/network-info");
    const data = await res.json();
    localPort = data.port || "5000";
    const badge = document.getElementById("badgeLanUrl");
    const decUrl = document.getElementById("decoderLanUrl");
    if (badge) badge.innerText = `Wi-Fi: ${data.lan_ip}:${localPort}`;
    if (decUrl) decUrl.innerText = data.receiver_url;
  } catch (err) {
    console.error("Could not load LAN info:", err);
  }
}

function copyLanUrl() {
  const txt = document.getElementById("decoderLanUrl").innerText;
  if (navigator.clipboard) {
    navigator.clipboard.writeText(txt);
    const btn = document.getElementById("btnCopyLan");
    if (btn) {
      btn.innerText = "Copied";
      setTimeout(() => { btn.innerText = "Copy"; }, 1200);
    }
  }
}

function initSocketListener() {
  if (typeof io !== "undefined") {
    try {
      const socket = io();
      socket.on("watermarked_received", (info) => {
        onWatermarkedArrived(info);
      });
      socket.on("peer_paired", (info) => {
        onPeerPaired(info);
      });
      socket.on("esp_ref_bits_received", (info) => {
        updateEspRefBanner(info);
      });
    } catch (e) {
      console.warn("Socket.IO fallback to HTTP polling:", e);
    }
  }
  // Always keep lightweight polling active as an offline-safe fallback
  if (!pollTimer) {
    pollTimer = setInterval(checkReceivedLatest, 2500);
  }
}

async function checkReceivedLatest() {
  try {
    const res = await fetch("/api/received-latest");
    const data = await res.json();
    if (data.pair_counter && data.pair_counter !== lastSeenPairCounter) {
      onPeerPaired({
        sender_name: data.paired_sender_name,
        paired_at: data.paired_at,
        pair_counter: data.pair_counter,
      });
    }
    if (data.has_file && data.event_counter !== lastSeenEventCounter) {
      onWatermarkedArrived(data);
    } else if (data.has_ref_bits) {
      updateEspRefBanner(data);
    }
  } catch (err) {
    // Ignore transient network polls
  }
}

function onPeerPaired(info) {
  lastSeenPairCounter = info.pair_counter || (lastSeenPairCounter + 1);
  const badge = document.getElementById("receiverConnBadge");
  if (badge && info.sender_name) {
    badge.innerText = `Paired: ${info.sender_name} (${info.paired_at})`;
    badge.classList.add("active");
  }
}

function onWatermarkedArrived(info) {
  lastSeenEventCounter = info.event_counter || (lastSeenEventCounter + 1);
  const bar = document.getElementById("incomingStatusBar");
  const txt = document.getElementById("incomingStatusText");
  const dot = document.getElementById("receiverNotifyDot");

  bar.classList.add("ready");
  const repLabel = info.repetitions > 1 ? ` (${info.repetitions}x vote)` : "";
  txt.innerText = `Received ${info.filename} from ${info.sender_name} at ${info.received_at} (${info.duration_s}s, N=${info.frame_size}, band=[8..${info.band_high || 256}], ${info.n_bits} bits${repLabel}).`;
  if (document.getElementById("viewDecoder").style.display === "none") {
    dot.style.display = "inline-block";
  }

  document.getElementById("decFrameSize").value = String(info.frame_size || 2048);
  document.getElementById("decBandHigh").value = String(info.band_high || 256);
  document.getElementById("decRepetitions").value = String(info.repetitions || 1);
  document.getElementById("decNBits").value = String(info.n_bits || 32);

  // In Single-PC Test Mode, auto-sync the reference ID so flipped bits stay highlighted on PC #2
  if (currentRole === "test") {
    const encPayload = (document.getElementById("inputPayload")?.value || "").trim();
    const refEl = document.getElementById("decRefPayload");
    if (refEl && encPayload.length === (info.n_bits || 32)) {
      refEl.value = encPayload;
    }
  }

  // Auto-run blind extraction if a key is entered
  updateEspRefBanner(info);
  if (document.getElementById("decKey").value.trim()) {
    runBlindDecode();
  }
}

function updateEspRefBanner(info) {
  const bar = document.getElementById("espRefVerifyBar");
  const desc = document.getElementById("espRefDesc");
  const badge = document.getElementById("espRefBadge");
  if (!bar) return;
  if (info && info.has_ref_bits) {
    bar.style.display = "flex";
    const origN = info.ref_orig_n_bits || 32;
    const encN = info.ref_encoded_n_bits || origN;
    badge.className = "badge ok";
    badge.innerText = `ESP-NOW Ref Bits (${origN}b ID / ${encN}b Encoded)`;
    desc.innerText = "Sent separately over ESP-NOW RF (unused during blind decode) — click Verify to check against decoded output.";
  } else {
    bar.style.display = "none";
  }
}

function switchTab(tab) {
  const tabWorkbench = document.getElementById("tabWorkbench");
  const tabDecoder = document.getElementById("tabDecoder");
  const tabMic = document.getElementById("tabMic");

  const viewWorkbench = document.getElementById("viewWorkbench");
  const viewDecoder = document.getElementById("viewDecoder");
  const viewMic = document.getElementById("viewMic");

  tabWorkbench.classList.remove("active");
  tabDecoder.classList.remove("active");
  tabMic.classList.remove("active");

  viewWorkbench.style.display = "none";
  viewDecoder.style.display = "none";
  viewMic.style.display = "none";

  if (tab !== "mic" && isMicRunning) {
    toggleMicrophone();
  }

  if (tab === "workbench") {
    tabWorkbench.classList.add("active");
    viewWorkbench.style.display = "block";
  } else if (tab === "decoder") {
    tabDecoder.classList.add("active");
    viewDecoder.style.display = "block";
    document.getElementById("receiverNotifyDot").style.display = "none";
    checkReceivedLatest();
  } else {
    tabMic.classList.add("active");
    viewMic.style.display = "block";
  }
}

async function loadPresets() {
  try {
    const res = await fetch("/api/presets");
    const data = await res.json();
    if (data.presets && data.presets.length > 0) {
      const select = document.getElementById("selectAudio");
      const currentVal = select.value;
      select.innerHTML = "";
      data.presets.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p;
        opt.innerText = p + (p === "music.wav" ? " (Your Song, 17.5s)" : "");
        if (p === currentVal || (p === "music.wav" && !currentVal)) opt.selected = true;
        select.appendChild(opt);
      });
    }
  } catch (err) {
    console.error("Failed to load audio presets:", err);
  }
}

function randomizePayload() {
  let bits = "";
  for (let i = 0; i < 32; i++) {
    bits += Math.random() > 0.5 ? "1" : "0";
  }
  document.getElementById("inputPayload").value = bits;
  runPipeline();
}

async function handleFileUpload(event) {
  const file = event.target.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/api/upload", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (data.status === "success") {
      const select = document.getElementById("selectAudio");
      const opt = document.createElement("option");
      opt.value = data.filename;
      opt.innerText = `${data.filename} (${data.duration_s}s)`;
      opt.selected = true;
      select.prepend(opt);
      runPipeline();
    } else {
      alert("Upload error: " + (data.error || "Unknown error"));
    }
  } catch (err) {
    console.error("Upload failed:", err);
    alert("Upload failed. Check console.");
  }
}

async function runPipeline() {
  const btn = document.getElementById("btnProcess");
  const engine = currentSystemMode;
  const hasStickyAttack = activeAttackKey !== "none";
  const peerMac = (document.getElementById("inputEspPeerMac")?.value || "").trim();
  if (engine === "esp32_espnow" && !peerMac) {
    const statusEl = document.getElementById("peerTransferStatus");
    if (statusEl) {
      statusEl.style.display = "block";
      statusEl.className = "transfer-status err";
      statusEl.innerText = "Click 'Listen ESP-NOW' on PC #2, then click 'Scan Peers' here before running ESP32 + ESP-NOW.";
    }
    return;
  }
  btn.disabled = true;
  // When sticky attack is active in ESP32 mode, embed cleanly on ESP32 first, apply attack, then RF-send attacked WAV
  const processEngine = (engine === "esp32_espnow" && hasStickyAttack) ? "esp32" : engine;
  btn.innerText = engine === "esp32_espnow" ? "Embedding + RF Sending..." : "Processing...";

  const payload = {
    filename: document.getElementById("selectAudio").value,
    payload: document.getElementById("inputPayload").value,
    key: document.getElementById("inputKey").value,
    delta: parseFloat(document.getElementById("sliderDelta").value),
    band_high: "auto",
    repetitions: "auto",
    distortion_limit: 100.0,
    frame_size: 2048,
    compute_engine: processEngine,
    esp32_port: document.getElementById("selectEspPortEnc").value,
    peer_mac: peerMac,
  };

  try {
    const res = await fetch("/api/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (data.error) {
      alert("Error: " + data.error);
      return;
    }

    document.getElementById("valBer").innerText = data.ber.toFixed(4);
    const wrongBits = Math.round(data.ber * data.n_bits);
    document.getElementById("subBer").innerText = `${wrongBits} / ${data.n_bits} incorrect bits recovered`;

    const tagBer = document.getElementById("tagBer");
    if (data.ber === 0) {
      tagBer.innerText = "Perfect";
      tagBer.className = "metric-tag good";
      tagBer.style = "";
    } else {
      tagBer.innerText = `${(data.ber * 100).toFixed(1)}% Error`;
      tagBer.className = "metric-tag";
      tagBer.style.backgroundColor = "#fee2e2";
      tagBer.style.color = "#dc2626";
    }

    document.getElementById("valNc").innerText = (data.nc >= 0 ? "+" : "") + data.nc.toFixed(4);
    document.getElementById("valSnr").innerText = data.snr_db > 100 ? "> 99 dB" : `${data.snr_db.toFixed(2)} dB`;
    const totalEmbed = data.total_embed_bits || data.n_bits;
    document.getElementById("valCapacity").innerText = `${data.embedded_count} / ${totalEmbed}`;
    const chosenSummary = `[8..${data.band_high || 128}], ${data.repetitions || 1}x${data.repetitions > 1 ? " Vote" : ""}`;
    document.getElementById("subCapacity").innerText = `Auto chose ${chosenSummary} · ${data.skipped_count} skipped`;
    const pillEl = document.getElementById("autoConfigPill");
    if (pillEl) pillEl.innerText = `Auto: ${chosenSummary}`;

    const pOrig = document.getElementById("playerOriginal");
    const pWm = document.getElementById("playerWatermarked");
    pOrig.src = `/audio/original?t=${Date.now()}`;
    pWm.src = `/audio/watermarked?t=${Date.now()}`;
    document.getElementById("playerAttackedWrap").style.display = "none";

    bitCardsData = data.bit_cards;
    renderHwTelemetry("encHwTelemetry", data.hw_stats, true);
    renderRegisterGrid("registerGrid", bitCardsData, inspectFrame, activeFrameIndex);
    renderFlipTracker("encFlipTracker", data.flip_summary, data.extracted_payload, true);
    const matrixWrap = document.getElementById("attackMatrixWrap");
    if (matrixWrap) matrixWrap.style.display = "none";

    let initFrame = 0;
    if (bitCardsData.length > 1 && bitCardsData[0].confidence === 0 && bitCardsData[1].confidence > 0) {
      initFrame = 1;
    }
    inspectFrame(initFrame);

    // Sticky Channel Noise: keep selected attack applied automatically until user switches to Baseline
    if (hasStickyAttack) {
      const preset = ATTACK_PRESETS[activeAttackKey];
      const atkBtn = document.getElementById(`attackBtn_${activeAttackKey}`);
      await applyAttack(preset.type, preset.params, atkBtn);
      if (engine === "esp32_espnow") {
        await sendViaEspNow();
      }
    }
  } catch (err) {
    console.error("Pipeline run failed:", err);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<svg width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg> Embed &amp; Extract`;
  }
}

function renderRegisterGrid(gridId, cards, clickHandler, selectedIdx) {
  const grid = document.getElementById(gridId);
  grid.innerHTML = "";

  cards.forEach((c, idx) => {
    const chip = document.createElement("div");
    let statusClass = "matched";
    if (c.matched === false) statusClass = "mismatched";
    else if (c.matched === null) statusClass = "";

    chip.className = `bit-chip ${statusClass} ${idx === selectedIdx ? "selected" : ""}`;
    chip.id = `${gridId}_chip_${idx}`;
    chip.onclick = () => clickHandler(idx);

    chip.innerHTML = `
      <span class="bit-chip-label">B${String(idx).padStart(2, "0")}</span>
      <span class="bit-chip-val">${c.extracted_bit}</span>
    `;
    grid.appendChild(chip);
  });
}

async function inspectFrame(idx) {
  activeFrameIndex = idx;
  document.querySelectorAll("#registerGrid .bit-chip").forEach((el, i) => {
    el.classList.toggle("selected", i === idx);
  });
  document.getElementById("activeFrameBadge").innerText = `Selected: Frame ${idx} (Bit ${idx})`;

  try {
    const res = await fetch(`/api/frame-details/${idx}`);
    const data = await res.json();
    if (data.error) return;

    document.getElementById("dctSubtitle").innerText =
      `Frame ${idx} · ${data.time_start_s}s - ${data.time_end_s}s · N=${data.frame_size} · Band [${data.band_low}..${data.band_high}]`;
    document.getElementById("pairSubtitle").innerText =
      `Frame ${idx} · PRNG Derived Pair: (${data.pair.index_i}, ${data.pair.index_j})`;

    document.getElementById("boxCiIndex").innerText = `Coeff C[${data.pair.index_i}]`;
    document.getElementById("boxCiFreq").innerText = `Freq: ${data.pair.freq_i_hz} Hz`;
    document.getElementById("boxCiOrig").innerText = data.pair.orig_a_mag.toFixed(5);
    document.getElementById("boxCiMod").innerText = data.pair.wm_a_mag.toFixed(5);

    document.getElementById("boxCjIndex").innerText = `Coeff C[${data.pair.index_j}]`;
    document.getElementById("boxCjFreq").innerText = `Freq: ${data.pair.freq_j_hz} Hz`;
    document.getElementById("boxCjOrig").innerText = data.pair.orig_b_mag.toFixed(5);
    document.getElementById("boxCjMod").innerText = data.pair.wm_b_mag.toFixed(5);

    const b = data.pair.target_bit;
    const i = data.pair.index_i;
    const j = data.pair.index_j;
    document.getElementById("mathExplanation").innerHTML = `
      <strong>Embedding Rule for Bit ${b}:</strong><br>
      Enforce condition: <code>|C[${b === 1 ? i : j}]| &ge; |C[${b === 1 ? j : i}]| + &Delta;&middot;max(|C[${i}]|, |C[${j}]|)</code>.<br>
      Symmetric shift applied while preserving original coefficient signs.<br>
      <strong>Blind Extraction:</strong> <code>|C[${i}]'| ${data.pair.wm_a_mag > data.pair.wm_b_mag ? ">" : "<"} |C[${j}]'| &rArr; Bit ${data.pair.extracted_bit}</code> (Margin Confidence: <code>${data.pair.confidence.toFixed(5)}</code>).
    `;

    updateChartOrCanvas(dctChart, "dctChart", data.indices, data.dct_orig, data.dct_wm);
  } catch (err) {
    console.error("Frame inspection failed:", err);
  }
}

function createLineChart(canvasId, includeOriginal) {
  if (typeof Chart === "undefined") return null;
  const ctx = document.getElementById(canvasId).getContext("2d");
  const datasets = [];
  if (includeOriginal) {
    datasets.push({
      label: "Original |C[k]|",
      data: [],
      borderColor: "#94a3b8",
      borderWidth: 1.2,
      pointRadius: 0,
      fill: false,
      tension: 0.1,
    });
  }
  datasets.push({
    label: "Watermarked |C'[k]|",
    data: [],
    borderColor: "#2563eb",
    borderWidth: 1.5,
    pointRadius: 0,
    fill: false,
    tension: 0.1,
  });

  return new Chart(ctx, {
    type: "line",
    data: { labels: [], datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 200 },
      scales: {
        x: {
          title: { display: true, text: "DCT-II Coefficient Index (k)", font: { size: 11 } },
          grid: { color: "#f1f5f9" },
        },
        y: {
          title: { display: true, text: "Magnitude |C[k]|", font: { size: 11 } },
          grid: { color: "#f1f5f9" },
        },
      },
      plugins: {
        legend: { position: "top", labels: { font: { size: 11 }, boxWidth: 12 } },
      },
    },
  });
}

function initDctChart() {
  dctChart = createLineChart("dctChart", true);
}

function initDecoderDctChart() {
  decDctChart = createLineChart("decDctChart", false);
}

function updateChartOrCanvas(chartObj, canvasId, labels, origSeries, wmSeries) {
  if (chartObj) {
    chartObj.data.labels = labels;
    if (origSeries && chartObj.data.datasets.length === 2) {
      chartObj.data.datasets[0].data = origSeries;
      chartObj.data.datasets[1].data = wmSeries;
    } else {
      chartObj.data.datasets[0].data = wmSeries;
    }
    chartObj.update();
    return;
  }

  // Offline canvas fallback if CDN Chart.js is unavailable on isolated Wi-Fi
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext("2d");
  canvas.width = canvas.clientWidth || 600;
  canvas.height = canvas.clientHeight || 260;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const maxVal = Math.max(1e-6, ...wmSeries, ...(origSeries || [0]));
  const drawSeries = (vals, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    vals.forEach((v, i) => {
      const x = (i / Math.max(1, vals.length - 1)) * canvas.width;
      const y = canvas.height - (v / maxVal) * (canvas.height - 20) - 10;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  if (origSeries) drawSeries(origSeries, "#94a3b8");
  drawSeries(wmSeries, "#2563eb");
}

async function applyAttack(type, params, btnEl) {
  document.querySelectorAll(".attack-btn").forEach((b) => b.classList.remove("active"));
  if (btnEl) btnEl.classList.add("active");

  try {
    const res = await fetch("/api/attack", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ type, ...params }),
    });
    const data = await res.json();
    if (data.error) {
      alert("Attack error: " + data.error);
      return;
    }

    document.getElementById("valBer").innerText = data.ber.toFixed(4);
    const wrongBits = Math.round(data.ber * data.bits.length);
    document.getElementById("subBer").innerText = `${wrongBits} / ${data.bits.length} incorrect bits recovered`;
    const tagBer = document.getElementById("tagBer");
    if (tagBer) {
      if (data.ber === 0) {
        tagBer.innerText = "Perfect";
        tagBer.className = "metric-tag good";
        tagBer.style = "";
      } else {
        tagBer.innerText = `${(data.ber * 100).toFixed(1)}% Error`;
        tagBer.className = "metric-tag";
        tagBer.style.backgroundColor = "#fee2e2";
        tagBer.style.color = "#dc2626";
      }
    }
    document.getElementById("valNc").innerText = (data.nc >= 0 ? "+" : "") + data.nc.toFixed(4);
    document.getElementById("valSnr").innerText = data.snr_db > 100 ? "> 99 dB" : `${data.snr_db.toFixed(2)} dB`;
    document.getElementById("activeAttackBadge").innerText = data.attack_description;

    const pAtkWrap = document.getElementById("playerAttackedWrap");
    const pAtk = document.getElementById("playerAttacked");
    if (type !== "none") {
      pAtkWrap.style.display = "flex";
      pAtk.src = `/audio/attacked?t=${Date.now()}`;
    } else {
      pAtkWrap.style.display = "none";
    }

    data.bits.forEach((b, idx) => {
      const chip = document.getElementById(`registerGrid_chip_${idx}`);
      if (chip) {
        chip.className = `bit-chip ${b.matched ? "matched" : "mismatched"} ${idx === activeFrameIndex ? "selected" : ""}`;
        chip.querySelector(".bit-chip-val").innerText = b.extracted_bit;
      }
    });
    renderFlipTracker("encFlipTracker", data.flip_summary, data.extracted_payload, true);
  } catch (err) {
    console.error("Attack simulation failed:", err);
  }
}

async function runAttackMatrix() {
  const btn = document.getElementById("btnAttackMatrix");
  const wrap = document.getElementById("attackMatrixWrap");
  if (!btn || !wrap) return;
  btn.disabled = true;
  btn.innerText = "Running Sweep...";

  try {
    const res = await fetch("/api/attack-matrix", { method: "POST" });
    const data = await res.json();
    if (data.error) {
      alert("Sweep Error: " + data.error);
      return;
    }

    const rowsHtml = data.rows.map((r) => {
      const flipText = r.flipped_labels.length > 0 ? r.flipped_labels.join(", ") : "None";
      const berBadge = r.ber === 0
        ? `<span class="badge ok">0.0000</span>`
        : `<span class="badge warn">${r.ber.toFixed(4)}</span>`;
      const healCol = data.repetitions > 1
        ? `${r.raw_flips} / ${r.raw_total} (${r.healed_flips} healed)`
        : `${r.raw_flips} / ${r.raw_total}`;
      return `<tr>
        <td><strong>${r.label}</strong></td>
        <td style="font-family: var(--font-mono);">${r.snr_db.toFixed(2)} dB</td>
        <td style="font-family: var(--font-mono);">${healCol}</td>
        <td>${berBadge}</td>
        <td style="font-family: var(--font-mono); color: ${r.final_flips > 0 ? "var(--danger)" : "#065f46"};">${flipText}</td>
      </tr>`;
    }).join("");

    wrap.style.display = "block";
    wrap.innerHTML = `<table class="attack-matrix-table">
      <thead>
        <tr>
          <th>Condition ([8..${data.band_high}], ${data.repetitions}x)</th>
          <th>Audio SNR</th>
          <th>Raw Frame Flips</th>
          <th>Final BER</th>
          <th>Flipped Bits</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>`;
  } catch (err) {
    console.error("Attack matrix failed:", err);
  } finally {
    btn.disabled = false;
    btn.innerText = "Run Noise & Attack Sweep";
  }
}

// --------------------------------------------------------------------------
// 2-PC Wi-Fi Connection, Transfer & Blind Decoder Controls
// --------------------------------------------------------------------------

function fillLoopbackUrl() {
  const url = `http://127.0.0.1:${localPort || "5000"}`;
  document.getElementById("inputPeerUrl").value = url;
  connectToPeer();
}

async function connectToPeer() {
  const peerUrl = document.getElementById("inputPeerUrl").value.trim();
  const statusEl = document.getElementById("peerTransferStatus");
  const badge = document.getElementById("senderConnBadge");
  const btn = document.getElementById("btnConnectPeer");

  statusEl.style.display = "block";
  statusEl.className = "transfer-status";
  statusEl.innerText = `Checking Wi-Fi connection to ${peerUrl || "..."}...`;
  btn.disabled = true;

  try {
    const res = await fetch("/api/connect-peer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ peer_url: peerUrl }),
    });
    const data = await res.json();
    if (res.ok && data.status === "connected") {
      localStorage.setItem("wm_peer_url", data.peer_url);
      badge.innerText = `Connected: ${data.receiver_hostname}`;
      badge.classList.add("active");
      statusEl.className = "transfer-status ok";
      statusEl.innerText = `Paired with Receiver PC "${data.receiver_hostname}" (${data.peer_url}) at ${data.paired_at}. Ready to send watermarked audio.`;
    } else {
      badge.innerText = "Connection Failed";
      badge.classList.remove("active");
      statusEl.className = "transfer-status err";
      statusEl.innerText = data.error || "Could not connect to Receiver PC.";
    }
  } catch (err) {
    badge.innerText = "Connection Failed";
    badge.classList.remove("active");
    statusEl.className = "transfer-status err";
    statusEl.innerText = "Network error while checking Receiver PC.";
  } finally {
    btn.disabled = false;
  }
}

async function sendToPeer() {
  const peerUrl = document.getElementById("inputPeerUrl").value.trim();
  const useAttacked = document.getElementById("chkSendAttacked").checked;
  const statusEl = document.getElementById("peerTransferStatus");
  const btn = document.getElementById("btnSendPeer");

  statusEl.style.display = "block";
  statusEl.className = "transfer-status";
  statusEl.innerText = "Sending watermarked WAV over Wi-Fi...";
  btn.disabled = true;

  try {
    const res = await fetch("/api/send-to-peer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ peer_url: peerUrl, use_attacked: useAttacked }),
    });
    const data = await res.json();
    if (res.ok && data.status === "sent") {
      const kb = (data.bytes_sent / 1024).toFixed(1);
      statusEl.className = "transfer-status ok";
      statusEl.innerText = `Sent ${kb} KB watermarked WAV to ${data.peer_url}. Receiver confirmed at ${data.receiver_response.received_at}. (Zero original audio or key sent.)`;
    } else {
      statusEl.className = "transfer-status err";
      statusEl.innerText = data.error || "Transfer failed.";
    }
  } catch (err) {
    statusEl.className = "transfer-status err";
    statusEl.innerText = "Network error while sending to Receiver PC.";
  } finally {
    btn.disabled = false;
  }
}

async function handleDecoderUpload(event) {
  const file = event.target.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);
  formData.append("key", document.getElementById("decKey").value);
  formData.append("frame_size", document.getElementById("decFrameSize").value);
  formData.append("band_high", document.getElementById("decBandHigh").value);
  formData.append("repetitions", document.getElementById("decRepetitions").value);
  formData.append("n_bits", document.getElementById("decNBits").value);
  formData.append("reference_payload", document.getElementById("decRefPayload").value.trim());
  formData.append("compute_engine", currentDecEngine);
  formData.append("esp32_port", document.getElementById("selectEspPortDec").value);

  await submitBlindDecodeRequest("/api/blind-decode", { method: "POST", body: formData });
}

async function runBlindDecode() {
  let refVal = document.getElementById("decRefPayload").value.trim();
  const nBits = parseInt(document.getElementById("decNBits").value, 10);
  if (!refVal && currentRole === "test") {
    const encPayload = (document.getElementById("inputPayload")?.value || "").trim();
    if (encPayload.length === nBits) {
      refVal = encPayload;
      document.getElementById("decRefPayload").value = encPayload;
    }
  }
  const payload = {
    key: document.getElementById("decKey").value,
    frame_size: parseInt(document.getElementById("decFrameSize").value, 10),
    band_high: parseInt(document.getElementById("decBandHigh").value, 10),
    repetitions: parseInt(document.getElementById("decRepetitions").value, 10),
    n_bits: nBits,
    reference_payload: refVal,
    compute_engine: currentDecEngine,
    esp32_port: document.getElementById("selectEspPortDec").value,
  };

  await submitBlindDecodeRequest("/api/blind-decode", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

async function submitBlindDecodeRequest(url, options) {
  const btn = document.getElementById("btnBlindDecode");
  btn.disabled = true;
  btn.innerText = "Decoding...";

  try {
    const res = await fetch(url, options);
    const data = await res.json();
    if (data.error) {
      alert("Blind Decode Error: " + data.error);
      return;
    }

    document.getElementById("decoderResultCard").style.display = "block";
    document.getElementById("decoderInspectorGrid").style.display = "grid";

    document.getElementById("decMetaSubtitle").innerText =
      `Source: ${data.filename} (${data.sender_name}, ${data.duration_s}s) · Extracted blindly at ${data.received_at}`;
    document.getElementById("decExtractedString").innerText = data.extracted_payload;
    document.getElementById("decMeanConf").innerText = data.mean_confidence.toFixed(5);
    document.getElementById("decErasures").innerText = `${data.n_erasures} / ${data.n_bits}`;
    document.getElementById("decBer").innerText = data.eval_ber !== null ? data.eval_ber.toFixed(4) : "N/A";
    document.getElementById("decNc").innerText = data.eval_nc !== null ? (data.eval_nc >= 0 ? "+" : "") + data.eval_nc.toFixed(4) : "N/A";

    const player = document.getElementById("playerReceived");
    player.src = `/audio/received?t=${Date.now()}`;

    decBitCardsData = data.bit_cards || [];
    const detailsEl = document.getElementById("decVerifyDetails");
    if (detailsEl) {
      detailsEl.style.display = "none";
      detailsEl.innerHTML = "";
    }
    updateEspRefBanner(data);

    renderHwTelemetry("decHwTelemetry", data.hw_stats, false);
    renderRegisterGrid("decRegisterGrid", decBitCardsData, inspectDecoderFrame, decActiveFrameIndex);
    renderFlipTracker("decFlipTracker", data.flip_summary, data.extracted_payload, false);
    const firstActive = decBitCardsData.length > 1 && decBitCardsData[0].confidence === 0 ? 1 : 0;
    inspectDecoderFrame(firstActive);
  } catch (err) {
    console.error("Blind decode failed:", err);
  } finally {
    btn.disabled = false;
    btn.innerText = "Blindly Extract";
  }
}

async function inspectDecoderFrame(idx) {
  decActiveFrameIndex = idx;
  document.querySelectorAll("#decRegisterGrid .bit-chip").forEach((el, i) => {
    el.classList.toggle("selected", i === idx);
  });

  try {
    const res = await fetch(`/api/decoder-frame-details/${idx}`);
    const data = await res.json();
    if (data.error) return;

    document.getElementById("decDctSubtitle").innerText =
      `Frame ${idx} · ${data.time_start_s}s - ${data.time_end_s}s · Blind Extraction (No Original Audio)`;
    document.getElementById("decPairSubtitle").innerText =
      `Frame ${idx} · Key-Derived Pair: (${data.pair.index_i}, ${data.pair.index_j})`;

    document.getElementById("decBoxCiIndex").innerText = `Coeff C[${data.pair.index_i}]`;
    document.getElementById("decBoxCiFreq").innerText = `Freq: ${data.pair.freq_i_hz} Hz`;
    document.getElementById("decBoxCiMod").innerText = data.pair.wm_a_mag.toFixed(5);

    document.getElementById("decBoxCjIndex").innerText = `Coeff C[${data.pair.index_j}]`;
    document.getElementById("decBoxCjFreq").innerText = `Freq: ${data.pair.freq_j_hz} Hz`;
    document.getElementById("decBoxCjMod").innerText = data.pair.wm_b_mag.toFixed(5);

    const i = data.pair.index_i;
    const j = data.pair.index_j;
    document.getElementById("decMathExplanation").innerHTML = `
      <strong>Blind Decision Rule:</strong><br>
      Compare <code>|C'[${i}]| = ${data.pair.wm_a_mag.toFixed(5)}</code> vs <code>|C'[${j}]| = ${data.pair.wm_b_mag.toFixed(5)}</code>.<br>
      Since <code>|C'[${i}]| ${data.pair.wm_a_mag > data.pair.wm_b_mag ? ">" : "&le;"} |C'[${j}]|</code> &rArr; Extracted <strong>Bit ${data.pair.extracted_bit}</strong> (Confidence: <code>${data.pair.confidence.toFixed(5)}</code>).
    `;

    updateChartOrCanvas(decDctChart, "decDctChart", data.indices, null, data.dct_wm);
  } catch (err) {
    console.error("Decoder frame inspection failed:", err);
  }
}

// --------------------------------------------------------------------------
// PC Microphone Capture & Real-Time DCT Probe
// --------------------------------------------------------------------------

async function toggleMicRecording() {
  const btn = document.getElementById("btnMicRecord");
  const statusEl = document.getElementById("micRecordStatus");

  if (!isMicRecording) {
    if (isMicRunning) stopMicrophone();
    recordedChunks = [];
    await startMicrophone(true);
    isMicRecording = true;
    btn.innerText = "Stop & Load Clip into Encoder";
    btn.style.backgroundColor = "#dc2626";
    statusEl.innerText = "Recording at 44.1 kHz... speak or play music for at least 2.5 seconds, then click Stop.";
  } else {
    isMicRecording = false;
    stopMicrophone();
    btn.innerText = "Record Mic Clip (for Watermarking)";
    btn.style.backgroundColor = "";

    const totalLen = recordedChunks.reduce((acc, c) => acc + c.length, 0);
    if (totalLen < 2048) {
      statusEl.innerText = "Recording too short. Please record for at least 2 seconds.";
      return;
    }

    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const chunk of recordedChunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }

    const wavBlob = encodePcm16Wav(merged, recordSampleRate);
    const filename = `mic_capture_${Date.now()}.wav`;
    const formData = new FormData();
    formData.append("file", wavBlob, filename);
    formData.append("trim_silence", "true");

    statusEl.innerText = "Uploading & trimming leading silence...";
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (data.status === "success") {
      await loadPresets();
      document.getElementById("selectAudio").value = data.filename;
      statusEl.innerText = `Saved ${data.filename} (${data.duration_s}s). Running encoder...`;
      switchTab("workbench");
      await runPipeline();
    } else {
      statusEl.innerText = "Upload error: " + (data.error || "Unknown error");
    }
  }
}

function encodePcm16Wav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  const writeString = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let pos = 44;
  for (let i = 0; i < samples.length; i++, pos += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(pos, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

async function toggleMicrophone() {
  const btn = document.getElementById("btnMicToggle");

  if (isMicRunning) {
    stopMicrophone();
    btn.innerText = "Start Live DCT Probe Only";
  } else {
    try {
      await startMicrophone(false);
      btn.innerText = "Stop Live DCT Probe";
      btn.style.backgroundColor = "#dc2626";
      btn.style.color = "#ffffff";
    } catch (err) {
      console.error("Microphone access failed:", err);
      alert("Microphone access failed: " + err.message);
    }
  }
}

async function startMicrophone(captureChunks) {
  audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 44100 });
  recordSampleRate = audioCtx.sampleRate;
  micStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });

  micSource = audioCtx.createMediaStreamSource(micStream);
  analyserNode = audioCtx.createAnalyser();
  analyserNode.fftSize = 2048;
  scriptNode = audioCtx.createScriptProcessor(2048, 1, 1);

  micSource.connect(analyserNode);
  analyserNode.connect(scriptNode);
  scriptNode.connect(audioCtx.destination);

  let lastSendTime = 0;

  scriptNode.onaudioprocess = (e) => {
    const input = e.inputBuffer.getChannelData(0);
    if (captureChunks && isMicRecording) {
      recordedChunks.push(new Float32Array(input));
    }
    const now = Date.now();
    if (now - lastSendTime > 200) {
      lastSendTime = now;
      sendMicChunkToBackend(Array.from(input));
    }
  };

  isMicRunning = true;
  drawMicOscilloscope();
}

function stopMicrophone() {
  if (scriptNode) scriptNode.disconnect();
  if (analyserNode) analyserNode.disconnect();
  if (micSource) micSource.disconnect();
  if (micStream) micStream.getTracks().forEach((t) => t.stop());
  if (audioCtx) audioCtx.close();

  isMicRunning = false;
  const probeBtn = document.getElementById("btnMicToggle");
  probeBtn.style.backgroundColor = "";
  probeBtn.style.color = "";
}

function drawMicOscilloscope() {
  if (!isMicRunning || !analyserNode) return;

  const canvas = document.getElementById("micScopeCanvas");
  const ctx = canvas.getContext("2d");
  const bufferLength = analyserNode.frequencyBinCount;
  const dataArray = new Uint8Array(bufferLength);

  analyserNode.getByteTimeDomainData(dataArray);

  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  ctx.lineWidth = 2;
  ctx.strokeStyle = "#38bdf8";
  ctx.beginPath();

  const sliceWidth = canvas.width / bufferLength;
  let x = 0;

  for (let i = 0; i < bufferLength; i++) {
    const v = dataArray[i] / 128.0;
    const y = (v * canvas.height) / 2;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
    x += sliceWidth;
  }

  ctx.lineTo(canvas.width, canvas.height / 2);
  ctx.stroke();

  requestAnimationFrame(drawMicOscilloscope);
}

async function sendMicChunkToBackend(samples) {
  try {
    const res = await fetch("/api/live-mic-chunk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ samples }),
    });
    const data = await res.json();

    if (data.status === "processed") {
      document.getElementById("micRmsBadge").innerText = `RMS: ${data.rms.toFixed(5)}`;
      document.getElementById("micPair").innerText = `Pair (${data.probe_pair[0]}, ${data.probe_pair[1]})`;
      document.getElementById("micMags").innerText = `|Ci|=${data.ai_mag.toFixed(5)}, |Cj|=${data.aj_mag.toFixed(5)}`;
      document.getElementById("micBit").innerText = `Bit ${data.probe_bit} (Conf: ${data.probe_confidence.toFixed(5)})`;
    }
  } catch (err) {
    console.error("Live mic chunk error:", err);
  }
}

/* =========================================================
 * ESP32 USB Hardware Coprocessor & ESP-NOW Wireless Controls
 * ========================================================= */

let espRxPollTimer = null;

function setSystemMode(mode) {
  currentSystemMode = mode === "esp32_espnow" ? "esp32_espnow" : "python";
  const isEsp = currentSystemMode === "esp32_espnow";
  localStorage.setItem("wm_system_mode", currentSystemMode);

  const btnPy = document.getElementById("modeBtnPython");
  const btnEsp = document.getElementById("modeBtnEspNow");
  if (btnPy) btnPy.classList.toggle("active", !isEsp);
  if (btnEsp) btnEsp.classList.toggle("active", isEsp);

  document.getElementById("wifiTransferControls").style.display = isEsp ? "none" : "flex";
  document.getElementById("espNowTransferControls").style.display = isEsp ? "flex" : "none";

  const telemetryEl = document.getElementById("encHwTelemetry");
  const sub = document.getElementById("transferBarSub");
  if (isEsp) {
    refreshEsp32Ports();
    sub.innerHTML = "Embeds on <strong>ESP32 #1</strong> and streams audio frames over <strong>2.4 GHz ESP-NOW RF</strong> directly to <strong>ESP32 #2</strong> (no Wi-Fi HTTP).";
  } else {
    if (telemetryEl) telemetryEl.style.display = "none";
    sub.innerHTML = "Runs DCT watermarking on PC CPU and transfers watermarked WAV to PC #2 over local Wi-Fi HTTP.";
  }
}

function setDecEngine(mode) {
  currentDecEngine = mode === "esp32" ? "esp32" : "python";
  const isEsp = currentDecEngine === "esp32";
  localStorage.setItem("wm_dec_engine", currentDecEngine);

  const btnPy = document.getElementById("decModePythonBtn");
  const btnEsp = document.getElementById("decModeEspBtn");
  if (btnPy) btnPy.classList.toggle("active", !isEsp);
  if (btnEsp) btnEsp.classList.toggle("active", isEsp);

  const wrapEl = document.getElementById("decEspPortWrap");
  const telemetryEl = document.getElementById("decHwTelemetry");
  if (isEsp) {
    wrapEl.style.display = "flex";
    refreshEsp32Ports();
  } else {
    wrapEl.style.display = "none";
    telemetryEl.style.display = "none";
  }
}

function syncEspPort(sourceScope) {
  // Intentionally allow Encoder (e.g. COM11) and Decoder (e.g. COM14) to target distinct ESP32 ports.
  void sourceScope;
}

async function refreshEsp32Ports() {
  try {
    const res = await fetch("/api/esp32/ports");
    const data = await res.json();
    const ports = data.ports || [];

    ["selectEspPortEnc", "selectEspPortDec"].forEach((selId, idx) => {
      const sel = document.getElementById(selId);
      if (!sel) return;
      const prev = sel.value;
      sel.innerHTML = "";
      if (ports.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.text = "No USB COM port found";
        sel.appendChild(opt);
      } else {
        ports.forEach((p) => {
          const opt = document.createElement("option");
          opt.value = p.device;
          opt.text = `${p.device} — ${p.description}`;
          sel.appendChild(opt);
        });
        if (prev && ports.some((p) => p.device === prev)) {
          sel.value = prev;
        } else if (idx === 1 && ports.length >= 2) {
          sel.value = ports[1].device;
        } else if (data.default_port) {
          sel.value = data.default_port;
        }
      }
    });
  } catch (err) {
    console.error("Failed to list ESP32 serial ports:", err);
  }
}

async function pingEsp32Node(scope) {
  const isEnc = scope === "enc";
  const portSel = document.getElementById(isEnc ? "selectEspPortEnc" : "selectEspPortDec");
  const statusEl = document.getElementById(isEnc ? "encEspStatus" : "decEspStatus");
  const btnEl = document.getElementById(isEnc ? "btnPingEspEnc" : "btnPingEspDec");

  btnEl.disabled = true;
  statusEl.className = "badge";
  statusEl.innerText = "Pinging...";

  try {
    const res = await fetch("/api/esp32/ping", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ port: portSel.value }),
    });
    const data = await res.json();
    if (data.error) {
      statusEl.className = "badge warn";
      statusEl.innerText = "Offline";
      alert("ESP32 Ping Error: " + data.error);
    } else {
      statusEl.className = "badge ok";
      statusEl.innerText = `${data.port} Ready (${data.mac})`;
    }
  } catch (err) {
    statusEl.className = "badge warn";
    statusEl.innerText = "Error";
  } finally {
    btnEl.disabled = false;
  }
}

async function discoverEsp32Peers() {
  const port = document.getElementById("selectEspPortEnc").value;
  const btn = document.getElementById("btnScanEspPeers");
  const statusEl = document.getElementById("peerTransferStatus");
  const badge = document.getElementById("senderConnBadge");

  btn.disabled = true;
  btn.innerText = "Scanning...";
  statusEl.style.display = "block";
  statusEl.className = "transfer-status";
  statusEl.innerText = "Broadcasting ESP-NOW discovery scan...";

  try {
    const res = await fetch("/api/esp32/discover", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ port, scan_ms: 500 }),
    });
    const data = await res.json();
    if (data.error) {
      statusEl.className = "transfer-status err";
      statusEl.innerText = data.error;
      return;
    }
    const peers = data.peers || [];
    if (peers.length === 0) {
      statusEl.className = "transfer-status err";
      statusEl.innerText = "No listening ESP32 peers found. Enable 'Listen ESP-NOW' on Receiver ESP32 first, or paste its MAC.";
      return;
    }
    const best = peers[0];
    document.getElementById("inputEspPeerMac").value = best.mac;
    localStorage.setItem("wm_esp_peer_mac", best.mac);
    badge.innerText = `ESP-NOW Peer: ${best.mac}`;
    badge.classList.add("active");
    statusEl.className = "transfer-status ok";
    statusEl.innerText = `Found ${peers.length} ESP32 peer(s). Selected ${best.mac} (RSSI ${best.rssi} dBm, rx_ready=${best.rx_ready}).`;
  } catch (err) {
    statusEl.className = "transfer-status err";
    statusEl.innerText = "Failed to scan ESP-NOW peers.";
  } finally {
    btn.disabled = false;
    btn.innerText = "Scan Peers";
  }
}

async function sendViaEspNow() {
  const port = document.getElementById("selectEspPortEnc").value;
  const peerMac = document.getElementById("inputEspPeerMac").value.trim();
  const useAttacked = document.getElementById("chkSendAttackedEsp").checked;
  const statusEl = document.getElementById("peerTransferStatus");
  const badge = document.getElementById("senderConnBadge");
  const btn = document.getElementById("btnSendEspNow");

  if (!peerMac) {
    statusEl.style.display = "block";
    statusEl.className = "transfer-status err";
    statusEl.innerText = "Enter Receiver ESP32 MAC or click 'Scan Peers' first.";
    return;
  }

  localStorage.setItem("wm_esp_peer_mac", peerMac);
  btn.disabled = true;
  btn.innerText = "Transmitting RF...";
  statusEl.style.display = "block";
  statusEl.className = "transfer-status";
  statusEl.innerText = `Sending watermarked audio via ESP-NOW (${port || "Auto"} -> ${peerMac})...`;

  try {
    const res = await fetch("/api/esp32/wireless-send", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ port, peer_mac: peerMac, use_attacked: useAttacked }),
    });
    const data = await res.json();
    if (res.ok && data.status === "sent") {
      badge.innerText = `ESP-NOW Sent -> ${data.peer_mac}`;
      badge.classList.add("active");
      statusEl.className = "transfer-status ok";
      const refNote = data.ref_bits_sent ? ` + ${data.ref_encoded_n_bits} encoded ref bits sent separately (${data.ref_rf_ms} ms)` : "";
      statusEl.innerText = `ESP-NOW transfer complete! ${data.frames_sent} frames (${data.packets_sent} packets, ${data.retries} retries) from ${data.src_mac} -> ${data.peer_mac} in ${data.rf_total_ms} ms (${data.rf_ms_per_frame} ms/f)${refNote}.`;
    } else {
      statusEl.className = "transfer-status err";
      statusEl.innerText = data.error || "ESP-NOW transfer failed.";
    }
  } catch (err) {
    statusEl.className = "transfer-status err";
    statusEl.innerText = "Network error while triggering ESP-NOW transfer.";
  } finally {
    btn.disabled = false;
    btn.innerText = "Send via ESP-NOW";
  }
}

async function toggleEspRxListener() {
  const btn = document.getElementById("btnToggleEspRx");
  const port = document.getElementById("selectEspPortDec").value;
  btn.disabled = true;

  try {
    const stRes = await fetch("/api/esp32/rx/status");
    const st = await stRes.json();

    if (st.running) {
      await fetch("/api/esp32/rx/stop", { method: "POST" });
      if (espRxPollTimer) {
        clearInterval(espRxPollTimer);
        espRxPollTimer = null;
      }
      refreshEspRxStatus();
    } else {
      const startRes = await fetch("/api/esp32/rx/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ port }),
      });
      const startData = await startRes.json();
      if (startData.error) {
        alert("ESP-NOW Listener Error: " + startData.error);
      } else {
        if (!espRxPollTimer) {
          espRxPollTimer = setInterval(refreshEspRxStatus, 1000);
        }
        refreshEspRxStatus();
      }
    }
  } catch (err) {
    console.error("Failed toggling ESP-NOW RX listener:", err);
  } finally {
    btn.disabled = false;
  }
}

async function refreshEspRxStatus() {
  try {
    const res = await fetch("/api/esp32/rx/status");
    const st = await res.json();
    const btn = document.getElementById("btnToggleEspRx");
    const badge = document.getElementById("decEspRxBadge");
    if (!btn || !badge) return;

    if (st.running) {
      btn.innerText = "Stop Listener";
      badge.style.display = "inline-block";
      badge.className = "badge ok";
      const prog = st.total_frames > 0 ? ` · ${st.frames_rx}/${st.total_frames} frames` : "";
      const rssi = st.last_rssi !== null ? ` (${st.last_rssi} dBm)` : "";
      badge.innerText = `RX @ ${st.port} (${st.mac})${prog}${rssi}`;
      if (!espRxPollTimer) {
        espRxPollTimer = setInterval(refreshEspRxStatus, 1000);
      }
    } else {
      btn.innerText = "Listen ESP-NOW";
      if (st.last_error) {
        badge.style.display = "inline-block";
        badge.className = "badge warn";
        badge.innerText = `RX Stopped: ${st.last_error}`;
      } else {
        badge.style.display = "none";
      }
      if (espRxPollTimer) {
        clearInterval(espRxPollTimer);
        espRxPollTimer = null;
      }
    }
  } catch (err) {
    // ignore transient poll failure
  }
}

function renderHwTelemetry(elementId, hwStats, isEncoder) {
  const el = document.getElementById(elementId);
  if (!el) return;
  if (!hwStats) {
    el.style.display = "none";
    el.innerText = "";
    return;
  }
  el.style.display = "inline-block";
  if (hwStats.transport === "espnow") {
    el.innerText = `ESP32 ESP-NOW @ ${hwStats.port} (${hwStats.mac} -> ${hwStats.peer_mac}) · Embed ${hwStats.embed_ms_per_frame} ms/f · RF ${hwStats.rf_ms_per_frame} ms/f · ${hwStats.frames_sent} frames (${hwStats.retries} retries)`;
  } else if (isEncoder) {
    el.innerText = `ESP32 @ ${hwStats.port} (${hwStats.cpu_mhz} MHz) · Embed ${hwStats.embed_ms_per_frame} ms/f · Extract ${hwStats.extract_ms_per_frame} ms/f · Total ${hwStats.total_proc_ms} ms`;
  } else {
    el.innerText = `ESP32 @ ${hwStats.port} (${hwStats.cpu_mhz} MHz) · Extract ${hwStats.mean_proc_ms} ms/f · Total ${hwStats.total_proc_ms} ms`;
  }
}

function renderFlipTracker(elementId, flipSummary, extractedPayload, isEncoder) {
  const panel = document.getElementById(elementId);
  if (!panel) return;

  if (!flipSummary || !flipSummary.has_reference) {
    panel.style.display = "flex";
    panel.className = "flip-tracker-panel";
    panel.innerHTML = `<div class="flip-summary-row">
      <span>Pure Blind Extraction (no Reference ID entered — enter <em>Optional Ref ID</em> to highlight bit flips).</span>
    </div>`;
    return;
  }

  panel.style.display = "flex";
  const flips = flipSummary.flipped_bits || [];
  const isClean = flipSummary.final_flips === 0;
  panel.className = `flip-tracker-panel ${isClean ? "clean" : "has-flips"}`;

  const healNote = flipSummary.healed_flips > 0
    ? ` · 3x Vote healed ${flipSummary.healed_flips} / ${flipSummary.raw_flips} raw frame errors`
    : flipSummary.raw_total > flipSummary.expected_payload.length
    ? ` · Raw frame errors: ${flipSummary.raw_flips} / ${flipSummary.raw_total}`
    : "";

  const headerText = isClean
    ? `0 / ${flipSummary.expected_payload.length} Flipped Bits · Exact match recovered${healNote}`
    : `${flipSummary.final_flips} / ${flipSummary.expected_payload.length} Bit(s) Flipped under Noise/Attack${healNote}`;

  const chipsHtml = flips.length > 0
    ? `<div class="flip-chips-row">${flips.map((fb) => {
        const clickAttr = isEncoder ? `onclick="inspectFrame(${fb.index})"` : `onclick="inspectDecoderFrame(${fb.index})"`;
        return `<button type="button" class="flip-tag-btn" ${clickAttr} title="Click to inspect Frame ${fb.index}">${fb.label}: ${fb.expected}&rarr;${fb.extracted}</button>`;
      }).join("")}</div>`
    : "";

  const exp = flipSummary.expected_payload || "";
  const ext = extractedPayload || "";
  const expHtml = exp.split("").map((ch, idx) => `<span class="bit-diff-char ${ext[idx] !== ch ? "bad" : ""}">${ch}</span>`).join("");
  const extHtml = ext.split("").map((ch, idx) => `<span class="bit-diff-char ${exp[idx] !== ch ? "bad" : ""}">${ch}</span>`).join("");

  panel.innerHTML = `
    <div class="flip-summary-row">
      <span style="color: ${isClean ? "#065f46" : "var(--danger)"};">${headerText}</span>
    </div>
    ${chipsHtml}
    <div class="bit-diff-strip">
      <div><strong>Target:   </strong> ${expHtml}</div>
      <div><strong>Recovered:</strong> ${extHtml}</div>
    </div>
  `;
}

async function verifyAgainstEspRef() {
  const btn = document.getElementById("btnVerifyEspRef");
  const detailsEl = document.getElementById("decVerifyDetails");
  const badgeEl = document.getElementById("espRefBadge");
  if (btn) {
    btn.disabled = true;
    btn.innerText = "Verifying...";
  }
  try {
    const manualRef = (document.getElementById("decRefPayload")?.value || "").trim();
    const res = await fetch("/api/verify-received", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(manualRef ? { reference_payload: manualRef } : {}),
    });
    const data = await res.json();
    if (!res.ok || data.error) {
      alert("Verification Error: " + (data.error || "Failed"));
      return;
    }

    document.getElementById("decBer").innerText = data.eval_ber.toFixed(4);
    document.getElementById("decNc").innerText = (data.eval_nc >= 0 ? "+" : "") + data.eval_nc.toFixed(4);
    if (document.getElementById("decRefPayload") && !manualRef && data.ref_payload) {
      document.getElementById("decRefPayload").value = data.ref_payload;
    }

    if (Array.isArray(data.bit_matched) && decBitCardsData.length === data.bit_matched.length) {
      decBitCardsData = decBitCardsData.map((card, idx) => ({ ...card, matched: data.bit_matched[idx] }));
      renderRegisterGrid("decRegisterGrid", decBitCardsData, inspectDecoderFrame, decActiveFrameIndex);
    }
    renderFlipTracker("decFlipTracker", data.flip_summary, data.extracted_payload, false);

    if (badgeEl) {
      badgeEl.className = data.verified_match ? "badge ok" : "badge warn";
      badgeEl.innerText = data.verified_match
        ? "VERIFIED: Exact Payload Match"
        : `MISMATCH: ${data.flip_summary.final_flips} Bit(s) Flipped`;
    }

    if (detailsEl) {
      const encRow = data.ref_encoded_bits
        ? `<div style="margin-top: 6px;">
             <strong>Encoded Frame Bits (${data.encoded_matches} / ${data.encoded_total} matched, raw BER ${data.encoded_ber.toFixed(4)}):</strong><br>
             <code>Sent RF: ${data.ref_encoded_bits}</code><br>
             <code>Raw Dec: ${data.raw_extracted_bits}</code>
           </div>`
        : "";
      detailsEl.style.display = "block";
      detailsEl.innerHTML = `
        <div><strong>Post-Decode Verification vs. Separately Sent ESP-NOW Bits:</strong>
          <span style="font-weight: 700; color: ${data.verified_match ? "#065f46" : "var(--danger)"};">
            ${data.verified_match ? "PASS (BER 0.0000, NC +1.0000)" : `FAIL (BER ${data.eval_ber.toFixed(4)})`}
          </span>
        </div>
        ${encRow}
      `;
    }
  } catch (err) {
    console.error("ESP-NOW ref verification failed:", err);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerText = "Verify vs. Sent Encoded Bits";
    }
  }
}
