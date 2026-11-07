/**
 * dashboard.js — Frontend DSP Workbench & Real-Time Controller
 */

let activeFrameIndex = 0;
let bitCardsData = [];
let dctChart = null;

// Microphone Web Audio State
let audioCtx = null;
let micStream = null;
let micSource = null;
let analyserNode = null;
let scriptNode = null;
let isMicRunning = false;
let micBuffer = [];

// Initialize on DOM load
document.addEventListener("DOMContentLoaded", () => {
  loadPresets();
  initDctChart();
  runPipeline();
});

function switchTab(tab) {
  const tabWorkbench = document.getElementById("tabWorkbench");
  const tabMic = document.getElementById("tabMic");
  const viewWorkbench = document.getElementById("viewWorkbench");
  const viewMic = document.getElementById("viewMic");

  if (tab === "workbench") {
    tabWorkbench.classList.add("active");
    tabMic.classList.remove("active");
    viewWorkbench.style.display = "block";
    viewMic.style.display = "none";
    if (isMicRunning) toggleMicrophone();
  } else {
    tabWorkbench.classList.remove("active");
    tabMic.classList.add("active");
    viewWorkbench.style.display = "none";
    viewMic.style.display = "block";
  }
}

async function loadPresets() {
  try {
    const res = await fetch("/api/presets");
    const data = await res.json();
    if (data.presets && data.presets.length > 0) {
      const select = document.getElementById("selectAudio");
      select.innerHTML = "";
      data.presets.forEach(p => {
        const opt = document.createElement("option");
        opt.value = p;
        opt.innerText = p + (p.includes("music") ? " (Your Song, 17.5s)" : "");
        if (p === "music.wav") opt.selected = true;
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
      body: formData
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
  btn.disabled = true;
  btn.innerText = "Processing...";

  const payload = {
    filename: document.getElementById("selectAudio").value,
    payload: document.getElementById("inputPayload").value,
    key: document.getElementById("inputKey").value,
    delta: parseFloat(document.getElementById("sliderDelta").value),
    distortion_limit: 50.0,
    frame_size: 2048,
  };

  try {
    const res = await fetch("/api/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();

    if (data.error) {
      alert("Error: " + data.error);
      return;
    }

    // Update Telemetry HUD
    document.getElementById("valBer").innerText = data.ber.toFixed(4);
    const wrongBits = Math.round(data.ber * data.n_bits);
    document.getElementById("subBer").innerText = `${wrongBits} / ${data.n_bits} incorrect bits recovered`;
    
    const tagBer = document.getElementById("tagBer");
    if (data.ber === 0) {
      tagBer.innerText = "Perfect";
      tagBer.className = "metric-tag good";
    } else {
      tagBer.innerText = `${(data.ber * 100).toFixed(1)}% Error`;
      tagBer.className = "metric-tag";
      tagBer.style.backgroundColor = "#fee2e2";
      tagBer.style.color = "#dc2626";
    }

    document.getElementById("valNc").innerText = (data.nc >= 0 ? "+" : "") + data.nc.toFixed(4);
    document.getElementById("valSnr").innerText = data.snr_db > 100 ? "> 99 dB" : `${data.snr_db.toFixed(2)} dB`;
    document.getElementById("valCapacity").innerText = `${data.embedded_count} / ${data.n_bits}`;
    document.getElementById("subCapacity").innerText = `${data.skipped_count} frames skipped by distortion limit`;

    // Refresh Audio players
    const pOrig = document.getElementById("playerOriginal");
    const pWm = document.getElementById("playerWatermarked");
    pOrig.src = `/audio/original?t=${Date.now()}`;
    pWm.src = `/audio/watermarked?t=${Date.now()}`;
    document.getElementById("playerAttackedWrap").style.display = "none";

    // Build 32-Bit Register
    bitCardsData = data.bit_cards;
    renderRegisterGrid(bitCardsData);

    // Inspect first active frame (Frame 1 if Frame 0 is silent intro)
    let initFrame = 0;
    if (bitCardsData.length > 1 && bitCardsData[0].confidence === 0 && bitCardsData[1].confidence > 0) {
      initFrame = 1;
    }
    inspectFrame(initFrame);

  } catch (err) {
    console.error("Pipeline run failed:", err);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<svg width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg> Embed & Extract`;
  }
}

function renderRegisterGrid(cards) {
  const grid = document.getElementById("registerGrid");
  grid.innerHTML = "";

  cards.forEach((c, idx) => {
    const chip = document.createElement("div");
    chip.className = `bit-chip ${c.matched ? "matched" : "mismatched"} ${idx === activeFrameIndex ? "selected" : ""}`;
    chip.id = `bitChip_${idx}`;
    chip.onclick = () => inspectFrame(idx);

    chip.innerHTML = `
      <span class="bit-chip-label">B${String(idx).padStart(2, '0')}</span>
      <span class="bit-chip-val">${c.extracted_bit}</span>
    `;
    grid.appendChild(chip);
  });
}

async function inspectFrame(idx) {
  activeFrameIndex = idx;

  // Highlight selected chip
  document.querySelectorAll(".bit-chip").forEach((el, i) => {
    if (i === idx) el.classList.add("selected");
    else el.classList.remove("selected");
  });

  document.getElementById("activeFrameBadge").innerText = `Selected: Frame ${idx} (Bit ${idx})`;

  try {
    const res = await fetch(`/api/frame-details/${idx}`);
    const data = await res.json();

    if (data.error) return;

    // Update Subtitles
    document.getElementById("dctSubtitle").innerText = 
      `Frame ${idx} · ${data.time_start_s}s - ${data.time_end_s}s · N=2048 · Band [8..512]`;
    document.getElementById("pairSubtitle").innerText = 
      `Frame ${idx} · PRNG Derived Pair: (${data.pair.index_i}, ${data.pair.index_j})`;

    // Update Pair Details
    document.getElementById("boxCiIndex").innerText = `Coeff C[${data.pair.index_i}]`;
    document.getElementById("boxCiFreq").innerText = `Freq: ${data.pair.freq_i_hz} Hz`;
    document.getElementById("boxCiOrig").innerText = data.pair.orig_a_mag.toFixed(5);
    document.getElementById("boxCiMod").innerText = data.pair.wm_a_mag.toFixed(5);

    document.getElementById("boxCjIndex").innerText = `Coeff C[${data.pair.index_j}]`;
    document.getElementById("boxCjFreq").innerText = `Freq: ${data.pair.freq_j_hz} Hz`;
    document.getElementById("boxCjOrig").innerText = data.pair.orig_b_mag.toFixed(5);
    document.getElementById("boxCjMod").innerText = data.pair.wm_b_mag.toFixed(5);

    // Update Math Box
    document.getElementById("mathBitVal").innerText = data.pair.target_bit;
    document.getElementById("mathConf").innerText = data.pair.confidence.toFixed(5);

    const mathExp = document.getElementById("mathExplanation");
    const b = data.pair.target_bit;
    const i = data.pair.index_i;
    const j = data.pair.index_j;

    mathExp.innerHTML = `
      <strong>Embedding Rule for Bit ${b}:</strong><br>
      Enforce condition: <code>|C[${b === 1 ? i : j}]| &ge; |C[${b === 1 ? j : i}]| + &Delta;&middot;max(|C[${i}]|, |C[${j}]|)</code>.<br>
      Symmetric shift applied while preserving original coefficient signs.<br>
      <strong>Blind Extraction:</strong> <code>|C[${i}]'| ${data.pair.wm_a_mag > data.pair.wm_b_mag ? ">" : "<"} |C[${j}]'| &rArr; Bit ${data.pair.extracted_bit}</code> (Margin Confidence: <code>${data.pair.confidence.toFixed(5)}</code>).
    `;

    // Render DCT Spectrum on Canvas
    updateDctChart(data);

  } catch (err) {
    console.error("Frame inspection failed:", err);
  }
}

function initDctChart() {
  const ctx = document.getElementById("dctChart").getContext("2d");

  dctChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Original |C[k]|",
          data: [],
          borderColor: "#94a3b8",
          borderWidth: 1.2,
          pointRadius: 0,
          fill: false,
          tension: 0.1,
        },
        {
          label: "Watermarked |C'[k]|",
          data: [],
          borderColor: "#2563eb",
          borderWidth: 1.5,
          pointRadius: 0,
          fill: false,
          tension: 0.1,
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 250 },
      scales: {
        x: {
          title: { display: true, text: "DCT-II Coefficient Index (k)", font: { size: 11, family: "Inter" } },
          grid: { color: "#f1f5f9" }
        },
        y: {
          title: { display: true, text: "Magnitude |C[k]|", font: { size: 11, family: "Inter" } },
          grid: { color: "#f1f5f9" }
        }
      },
      plugins: {
        legend: {
          position: "top",
          labels: { font: { size: 11, family: "Inter" }, boxWidth: 12 }
        }
      }
    }
  });
}

function updateDctChart(data) {
  if (!dctChart) return;

  dctChart.data.labels = data.indices;
  dctChart.data.datasets[0].data = data.dct_orig;
  dctChart.data.datasets[1].data = data.dct_wm;
  dctChart.update();
}

async function applyAttack(type, params) {
  document.querySelectorAll(".attack-btn").forEach(b => b.classList.remove("active"));
  event.currentTarget.classList.add("active");

  try {
    const res = await fetch("/api/attack", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ type, ...params })
    });
    const data = await res.json();

    if (data.error) {
      alert("Attack error: " + data.error);
      return;
    }

    // Update HUD metrics
    document.getElementById("valBer").innerText = data.ber.toFixed(4);
    const wrongBits = Math.round(data.ber * data.bits.length);
    document.getElementById("subBer").innerText = `${wrongBits} / ${data.bits.length} incorrect bits recovered`;
    document.getElementById("valNc").innerText = (data.nc >= 0 ? "+" : "") + data.nc.toFixed(4);
    document.getElementById("valSnr").innerText = data.snr_db > 100 ? "> 99 dB" : `${data.snr_db.toFixed(2)} dB`;

    document.getElementById("activeAttackBadge").innerText = data.attack_description;

    // Show attacked audio player
    if (type !== "none") {
      const pAtkWrap = document.getElementById("playerAttackedWrap");
      const pAtk = document.getElementById("playerAttacked");
      pAtkWrap.style.display = "flex";
      pAtk.src = `/audio/attacked?t=${Date.now()}`;
    }

    // Update chip status in 32-bit register
    data.bits.forEach((b, idx) => {
      const chip = document.getElementById(`bitChip_${idx}`);
      if (chip) {
        chip.className = `bit-chip ${b.matched ? "matched" : "mismatched"} ${idx === activeFrameIndex ? "selected" : ""}`;
        chip.querySelector(".bit-chip-val").innerText = b.extracted_bit;
      }
    });

  } catch (err) {
    console.error("Attack simulation failed:", err);
  }
}

// --------------------------------------------------------------------------
// Real-Time Microphone Web Audio API Pipeline
// --------------------------------------------------------------------------

async function toggleMicrophone() {
  const btn = document.getElementById("btnMicToggle");

  if (isMicRunning) {
    stopMicrophone();
    btn.innerHTML = `
      <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path d="M12 1a3 3 0 00-3 3v8a3 3 0 006 0V4a3 3 0 00-3-3z"></path></svg>
      Start Microphone Stream
    `;
    btn.classList.remove("active");
  } else {
    try {
      await startMicrophone();
      btn.innerHTML = `
        <svg width="16" height="16" fill="currentColor" viewBox="0 0 24 24"><rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect></svg>
        Stop Microphone Stream
      `;
      btn.style.backgroundColor = "#dc2626";
    } catch (err) {
      console.error("Microphone access failed:", err);
      alert("Microphone access failed: " + err.message);
    }
  }
}

async function startMicrophone() {
  audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 44100 });
  micStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });

  micSource = audioCtx.createMediaStreamSource(micStream);
  analyserNode = audioCtx.createAnalyser();
  analyserNode.fftSize = 2048;

  // Use ScriptProcessor for 2048-sample chunk streaming
  scriptNode = audioCtx.createScriptProcessor(2048, 1, 1);

  micSource.connect(analyserNode);
  analyserNode.connect(scriptNode);
  scriptNode.connect(audioCtx.destination);

  let lastSendTime = 0;

  scriptNode.onaudioprocess = async (e) => {
    const input = e.inputBuffer.getChannelData(0);
    const now = Date.now();

    // Send chunk to backend every ~200ms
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
  if (micStream) micStream.getTracks().forEach(t => t.stop());
  if (audioCtx) audioCtx.close();

  isMicRunning = false;
  document.getElementById("btnMicToggle").style.backgroundColor = "";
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
      body: JSON.stringify({ samples })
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
