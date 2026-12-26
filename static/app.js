const state = {
  voices: [],
  activeVoiceId: "default",
  tags: {},
  activeTagCat: "emotion",
  history: [],
  recordedBlob: null,
  removeAudioFlag: false,
  modalSamples: [],
  mediaRecorder: null,
  recordTimer: null,
  recordSeconds: 0,
};

const $ = (id) => document.getElementById(id);

async function init() {
  bindEvents();
  await Promise.all([fetchStatus(), fetchTags(), fetchVoices(), fetchHistory()]);
  setInterval(fetchStatus, 8000);
}

async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const pill = $("serverStatus");
    const txt = $("serverStatusText");
    if (data.online) {
      pill.className = "status-pill online";
      txt.textContent = `SGLang-Omni Online (${data.model})`;
    } else {
      pill.className = "status-pill offline";
      txt.textContent = "SGLang-Omni Offline (port 8000)";
    }
    const gpuPill = $("gpuStatus");
    if (data.gpu) {
      const usedGb = (data.gpu.mem_used_mb / 1024).toFixed(1);
      const totalGb = (data.gpu.mem_total_mb / 1024).toFixed(1);
      $("gpuStatusText").textContent = `GPU ${usedGb}/${totalGb} GB • ${data.gpu.util_pct}%`;
      gpuPill.classList.remove("hidden");
    } else {
      gpuPill.classList.add("hidden");
    }
  } catch {
    $("serverStatus").className = "status-pill offline";
    $("serverStatusText").textContent = "Studio Backend Unreachable";
  }
}

async function fetchTags() {
  const res = await fetch("/api/tags");
  state.tags = await res.json();
  renderTags();
}

function renderTags() {
  const container = $("tagPills");
  const list = state.tags[state.activeTagCat] || [];
  container.innerHTML = "";
  list.forEach((item) => {
    const btn = document.createElement("button");
    btn.className = "tag-pill";
    btn.type = "button";
    btn.textContent = item.label;
    btn.title = item.tag;
    btn.addEventListener("click", () => insertAtCursor($("scriptInput"), item.tag + " "));
    container.appendChild(btn);
  });
}

function insertAtCursor(textarea, text) {
  const start = textarea.selectionStart ?? textarea.value.length;
  const end = textarea.selectionEnd ?? textarea.value.length;
  const before = textarea.value.slice(0, start);
  const after = textarea.value.slice(end);
  textarea.value = before + text + after;
  const newPos = start + text.length;
  textarea.selectionStart = textarea.selectionEnd = newPos;
  textarea.focus();
}

async function fetchVoices() {
  const res = await fetch("/api/voices");
  state.voices = await res.json();
  if (!state.voices.some((v) => v.id === state.activeVoiceId)) {
    state.activeVoiceId = "default";
  }
  renderVoices();
  applyVoiceDefaultsToSliders();
}

function getActiveVoice() {
  return state.voices.find((v) => v.id === state.activeVoiceId) || state.voices[0];
}

function renderVoices() {
  const list = $("voiceList");
  list.innerHTML = "";
  state.voices.forEach((v) => {
    const div = document.createElement("div");
    div.className = "voice-item" + (v.id === state.activeVoiceId ? " active" : "");
    div.addEventListener("click", () => {
      state.activeVoiceId = v.id;
      renderVoices();
      applyVoiceDefaultsToSliders();
    });

    const tags = [];
    if (v.samples && v.samples.length > 1) {
      tags.push(`${v.samples.length} samples (${v.combined_duration_sec || 0}s)`);
    } else if (v.audio_file) {
      tags.push(v.combined_duration_sec ? `Cloned (${v.combined_duration_sec}s)` : "Cloned Audio");
    }
    if (v.default_prefix) tags.push("Styled");
    if (v.pitch_semitones) tags.push(`Pitch ${v.pitch_semitones > 0 ? "+" : ""}${v.pitch_semitones}st`);
    if (v.speed && v.speed !== 1.0) tags.push(`${v.speed}x`);

    div.innerHTML = `
      <div class="voice-item-top">
        <span class="voice-name">${escapeHtml(v.name)}</span>
        ${v.builtin ? '<span class="voice-tag">Built-in</span>' : `<button class="btn btn-ghost btn-sm edit-voice-btn">Edit</button>`}
      </div>
      ${v.description ? `<div class="hint" style="margin-top:2px;">${escapeHtml(v.description)}</div>` : ""}
      ${tags.length ? `<div class="voice-meta">${tags.map((t) => `<span class="voice-tag">${escapeHtml(t)}</span>`).join("")}</div>` : ""}
    `;

    const editBtn = div.querySelector(".edit-voice-btn");
    if (editBtn) {
      editBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        openVoiceModal(v);
      });
    }

    list.appendChild(div);
  });

  const active = getActiveVoice();
  if (active) {
    $("activeVoiceBadge").textContent = `Voice: ${active.name}`;
  }
}

function applyVoiceDefaultsToSliders() {
  const v = getActiveVoice();
  if (!v) return;
  $("pitchSlider").value = v.pitch_semitones ?? 0;
  $("speedSlider").value = v.speed ?? 1.0;
  $("gainSlider").value = v.gain_db ?? 0;
  if ($("tempSlider")) $("tempSlider").value = 0.6;
  if ($("seedInput")) $("seedInput").value = "";
  updateSliderLabels();
}

function updateSliderLabels() {
  const p = parseFloat($("pitchSlider").value);
  const s = parseFloat($("speedSlider").value);
  const g = parseFloat($("gainSlider").value);
  $("pitchVal").textContent = `${p > 0 ? "+" : ""}${p.toFixed(1)} st`;
  $("speedVal").textContent = `${s.toFixed(2)}x`;
  $("gainVal").textContent = `${g > 0 ? "+" : ""}${g.toFixed(1)} dB`;
  if ($("tempSlider") && $("tempVal")) {
    const t = parseFloat($("tempSlider").value);
    $("tempVal").textContent = t === 0 ? "0.00 (greedy)" : t.toFixed(2);
  }
}

function updateModalSliderLabels() {
  const p = parseFloat($("modalPitch").value);
  const s = parseFloat($("modalSpeed").value);
  const g = parseFloat($("modalGain").value);
  $("modalPitchVal").textContent = `${p > 0 ? "+" : ""}${p.toFixed(1)} st`;
  $("modalSpeedVal").textContent = `${s.toFixed(2)}x`;
  $("modalGainVal").textContent = `${g > 0 ? "+" : ""}${g.toFixed(1)} dB`;
}

function setGenProgress(stage, pct, metaHtml) {
  $("genProgressBox").classList.remove("hidden");
  $("genProgressStage").textContent = stage;
  $("genProgressPct").textContent = `${pct}%`;
  $("genProgressFill").style.width = `${Math.max(2, Math.min(100, pct))}%`;
  if (metaHtml !== undefined) {
    $("genProgressMeta").innerHTML = metaHtml;
  }
}

async function generateSpeech() {
  const text = $("scriptInput").value.trim();
  if (!text) {
    showError("Type some text in the script box first.");
    return;
  }
  hideError();

  const btn = $("generateBtn");
  const btnText = $("generateBtnText");
  btn.disabled = true;
  const start = Date.now();
  let lastProgress = { generated_sec: 0, estimated_sec: 0, rtf: null, stage: "Connecting to SGLang-Omni...", percent: 4 };
  setGenProgress(lastProgress.stage, lastProgress.percent, `<span>Elapsed: 0.0s</span>`);

  const timer = setInterval(() => {
    const sec = ((Date.now() - start) / 1000).toFixed(1);
    btnText.textContent = `Generating... (${sec}s)`;
    const parts = [];
    if (lastProgress.generated_sec > 0 || lastProgress.estimated_sec > 0) {
      parts.push(`<span>Audio: ${lastProgress.generated_sec.toFixed(1)}s / ~${lastProgress.estimated_sec.toFixed(1)}s</span>`);
    }
    parts.push(`<span>Elapsed: ${sec}s</span>`);
    if (lastProgress.rtf) {
      parts.push(`<span>Speed: ${lastProgress.rtf.toFixed(2)}x RT</span>`);
    }
    $("genProgressMeta").innerHTML = parts.join("");
  }, 200);

  try {
    const temperature = $("tempSlider") ? parseFloat($("tempSlider").value) : 0.6;
    const seed =
      $("seedInput") && $("seedInput").value.trim() !== ""
        ? parseInt($("seedInput").value, 10)
        : null;
    console.log("[GENERATE] sampling:", { temperature, seed });

    const res = await fetch("/api/generate/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        voice_id: state.activeVoiceId,
        mood: $("moodSelect") ? $("moodSelect").value : "auto",
        temperature,
        seed,
        pitch_semitones: parseFloat($("pitchSlider").value),
        speed: parseFloat($("speedSlider").value),
        gain_db: parseFloat($("gainSlider").value),
      }),
    });

    if (!res.ok) {
      let msg = "Generation failed";
      try {
        const errData = await res.json();
        msg = errData.detail || msg;
      } catch {}
      throw new Error(msg);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalData = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let sepIdx;
      while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, sepIdx).trim();
        buffer = buffer.slice(sepIdx + 2);
        if (!block) continue;

        let evName = "message";
        let evDataStr = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) evName = line.slice(6).trim();
          else if (line.startsWith("data:")) evDataStr += line.slice(5).trim();
        }
        if (!evDataStr) continue;
        const payload = JSON.parse(evDataStr);

        if (evName === "progress") {
          lastProgress = { ...lastProgress, ...payload };
          const parts = [
            `<span>Audio: ${(payload.generated_sec ?? 0).toFixed(1)}s / ~${(payload.estimated_sec ?? 0).toFixed(1)}s</span>`,
            `<span>Elapsed: ${(payload.elapsed_sec ?? 0).toFixed(1)}s</span>`,
          ];
          if (payload.rtf) parts.push(`<span>Speed: ${payload.rtf.toFixed(2)}x RT</span>`);
          setGenProgress(payload.stage, payload.percent ?? 10, parts.join(""));
        } else if (evName === "error") {
          throw new Error(payload.detail || "Generation failed");
        } else if (evName === "complete") {
          finalData = payload;
        }
      }
    }

    if (!finalData) {
      throw new Error("Stream ended before audio completed.");
    }

    setGenProgress(
      "Complete!",
      100,
      `<span>Audio: ${(finalData.audio_sec ?? 0).toFixed(2)}s</span><span>Total time: ${finalData.elapsed_sec}s</span>`
    );

    $("playerCard").classList.remove("hidden");
    const moodInfo = finalData.ref_clip_id ? ` • mood: ${finalData.mood}` : "";
    const chunkInfo = finalData.chunks_count > 1 ? ` • ${finalData.chunks_count} chunks` : "";
    $("playerMeta").textContent = `Voice: ${finalData.voice_name}${moodInfo}${chunkInfo} • ${finalData.audio_sec ? finalData.audio_sec + "s audio • " : ""}${finalData.elapsed_sec}s`;
    $("mainAudio").src = finalData.audio_url;
    $("mainAudio").play().catch(() => {});
    $("downloadBtn").href = finalData.audio_url;
    $("downloadBtn").download = `${finalData.id}.wav`;

    await fetchHistory();
    fetchStatus();
  } catch (err) {
    $("genProgressBox").classList.add("hidden");
    showError(err.message);
  } finally {
    clearInterval(timer);
    btn.disabled = false;
    btnText.textContent = "Generate Speech";
  }
}

async function fetchHistory() {
  const res = await fetch("/api/history");
  state.history = await res.json();
  renderHistory();
}

function renderHistory() {
  const list = $("historyList");
  $("historyCount").textContent = `${state.history.length} clip${state.history.length === 1 ? "" : "s"}`;
  if (!state.history.length) {
    list.innerHTML = '<div class="empty-state">Generated audio clips will appear here.</div>';
    return;
  }

  list.innerHTML = "";
  state.history.forEach((item) => {
    const div = document.createElement("div");
    div.className = "history-item";
    div.innerHTML = `
      <div class="history-top">
        <div>
          <div class="history-text">${escapeHtml(item.text)}</div>
          <div class="subtitle">${escapeHtml(item.voice_name)} • ${item.elapsed_sec}s</div>
        </div>
        <div class="history-actions">
          <button class="btn btn-ghost btn-sm reuse-btn">Reuse</button>
          <a class="btn btn-secondary btn-sm" href="${item.audio_url}" download="${item.id}.wav">WAV</a>
          <button class="btn btn-danger btn-sm del-btn">×</button>
        </div>
      </div>
      <audio controls src="${item.audio_url}" style="width:100%; height:36px;"></audio>
    `;

    div.querySelector(".reuse-btn").addEventListener("click", () => {
      $("scriptInput").value = item.text;
      if (state.voices.some((v) => v.id === item.voice_id)) {
        state.activeVoiceId = item.voice_id;
        renderVoices();
      }
      $("pitchSlider").value = item.pitch_semitones ?? 0;
      $("speedSlider").value = item.speed ?? 1.0;
      $("gainSlider").value = item.gain_db ?? 0;
      updateSliderLabels();
    });

    div.querySelector(".del-btn").addEventListener("click", async () => {
      await fetch(`/api/history/${item.id}`, { method: "DELETE" });
      await fetchHistory();
    });

    list.appendChild(div);
  });
}

function renderModalSamples(voiceId) {
  const wrap = $("samplesListWrap");
  const list = $("samplesList");
  if (!state.modalSamples || !state.modalSamples.length) {
    wrap.classList.add("hidden");
    list.innerHTML = "";
    return;
  }
  wrap.classList.remove("hidden");
  const enabledCount = state.modalSamples.filter((s) => s.enabled !== false).length;
  const totalSec = state.modalSamples
    .filter((s) => s.enabled !== false)
    .reduce((acc, s) => acc + (s.duration_sec || 0), 0);
  $("samplesCountLabel").textContent = `${enabledCount}/${state.modalSamples.length} clips active (${totalSec.toFixed(1)}s raw)`;
  list.innerHTML = "";

  state.modalSamples.forEach((s, idx) => {
    const row = document.createElement("div");
    row.className = "sample-row";
    row.innerHTML = `
      <input type="checkbox" ${s.enabled !== false ? "checked" : ""} title="Include in combined reference" />
      <span class="sample-name" title="${escapeHtml(s.original_name)}">${escapeHtml(s.original_name)}</span>
      <span class="sample-dur">${(s.duration_sec || 0).toFixed(1)}s</span>
      <button type="button" class="btn btn-ghost btn-sm play-sample-btn" title="Preview">▶</button>
      <button type="button" class="btn btn-danger btn-sm del-sample-btn" title="Remove">×</button>
    `;
    row.querySelector('input[type="checkbox"]').addEventListener("change", (ev) => {
      state.modalSamples[idx].enabled = ev.target.checked;
      renderModalSamples(voiceId);
    });
    row.querySelector(".play-sample-btn").addEventListener("click", () => {
      const a = new Audio(`/api/voices/${voiceId}/samples/${s.id}/audio`);
      a.play().catch(() => {});
    });
    row.querySelector(".del-sample-btn").addEventListener("click", () => {
      state.modalSamples.splice(idx, 1);
      renderModalSamples(voiceId);
    });
    list.appendChild(row);
  });
}

function openVoiceModal(voice = null) {
  state.recordedBlob = null;
  state.removeAudioFlag = false;
  state.modalSamples = [];
  stopRecordingIfActive();

  $("voiceAudioFile").value = "";
  $("selectedFilesHint").classList.add("hidden");
  $("replaceSamplesCheck").checked = false;
  $("voiceModal").classList.remove("hidden");

  if (voice) {
    $("modalTitle").textContent = `Edit Voice: ${voice.name}`;
    $("voiceIdField").value = voice.id;
    $("voiceNameField").value = voice.name;
    $("voiceDescField").value = voice.description || "";
    $("voiceRefTextField").value = voice.ref_text || "";
    $("voicePrefixField").value = voice.default_prefix || "";
    $("modalPitch").value = voice.pitch_semitones ?? 0;
    $("modalSpeed").value = voice.speed ?? 1.0;
    $("modalGain").value = voice.gain_db ?? 0;
    $("modalMaxRefSec").value = voice.max_ref_seconds ?? 24;
    $("modalMaxRefSecVal").textContent = `${$("modalMaxRefSec").value}s`;
    $("deleteVoiceBtn").classList.remove("hidden");
    state.modalSamples = JSON.parse(JSON.stringify(voice.samples || []));
    renderModalSamples(voice.id);

    if (voice.audio_file) {
      $("existingAudioPreview").classList.remove("hidden");
      $("combinedAudioLabel").textContent = voice.combined_duration_sec
        ? `Combined Master Reference (${voice.combined_duration_sec}s)`
        : "Reference Audio";
      $("voicePreviewAudio").src = `/api/voices/${voice.id}/audio?t=${Date.now()}`;
    } else {
      $("existingAudioPreview").classList.add("hidden");
    }
  } else {
    $("modalTitle").textContent = "New Custom Voice";
    $("voiceIdField").value = "";
    $("voiceNameField").value = "";
    $("voiceDescField").value = "";
    $("voiceRefTextField").value = "";
    $("voicePrefixField").value = "";
    $("modalPitch").value = 0;
    $("modalSpeed").value = 1.0;
    $("modalGain").value = 0;
    $("modalMaxRefSec").value = 24;
    $("modalMaxRefSecVal").textContent = "24s";
    $("deleteVoiceBtn").classList.add("hidden");
    $("existingAudioPreview").classList.add("hidden");
    renderModalSamples("");
  }
  updateModalSliderLabels();
}

function closeVoiceModal() {
  stopRecordingIfActive();
  $("voiceModal").classList.add("hidden");
}

async function toggleRecording() {
  if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
    stopRecordingIfActive();
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const chunks = [];
    const mr = new MediaRecorder(stream);
    state.mediaRecorder = mr;
    mr.ondataavailable = (e) => {
      if (e.data.size > 0) chunks.push(e.data);
    };
    mr.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      const blob = new Blob(chunks, { type: mr.mimeType || "audio/webm" });
      state.recordedBlob = blob;
      state.removeAudioFlag = false;
      $("voicePreviewAudio").src = URL.createObjectURL(blob);
      $("existingAudioPreview").classList.remove("hidden");
      $("recordBtn").textContent = "🎤 Record Mic";
      $("recordingStatus").classList.add("hidden");
    };
    mr.start();
    state.recordSeconds = 0;
    $("recordBtn").textContent = "⏹ Stop Recording";
    $("recordingStatus").textContent = "Recording... 0s";
    $("recordingStatus").classList.remove("hidden");
    state.recordTimer = setInterval(() => {
      state.recordSeconds += 1;
      $("recordingStatus").textContent = `Recording... ${state.recordSeconds}s`;
    }, 1000);
  } catch (err) {
    alert("Microphone access denied or unavailable: " + err.message);
  }
}

function stopRecordingIfActive() {
  if (state.recordTimer) {
    clearInterval(state.recordTimer);
    state.recordTimer = null;
  }
  if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
    state.mediaRecorder.stop();
  }
}

async function saveVoiceForm(e) {
  e.preventDefault();
  const id = $("voiceIdField").value;
  const fd = new FormData();
  fd.append("name", $("voiceNameField").value);
  fd.append("description", $("voiceDescField").value);
  fd.append("ref_text", $("voiceRefTextField").value);
  fd.append("default_prefix", $("voicePrefixField").value);
  fd.append("pitch_semitones", $("modalPitch").value);
  fd.append("speed", $("modalSpeed").value);
  fd.append("gain_db", $("modalGain").value);
  fd.append("max_ref_seconds", $("modalMaxRefSec").value);

  const fileInput = $("voiceAudioFile");
  let hasZip = false;
  if (fileInput.files && fileInput.files.length > 0) {
    for (const f of fileInput.files) {
      if (f.name.toLowerCase().endsWith(".zip")) hasZip = true;
      fd.append("files", f);
    }
  } else if (state.recordedBlob) {
    fd.append("audio", state.recordedBlob, "recording.webm");
  }

  if (id) {
    fd.append("remove_audio", state.removeAudioFlag ? "true" : "false");
    fd.append("replace_samples", $("replaceSamplesCheck").checked ? "true" : "false");
    fd.append("samples_state_json", JSON.stringify(state.modalSamples));
  }

  const url = id ? `/api/voices/${id}` : "/api/voices";
  const method = id ? "PUT" : "POST";

  const progBox = $("voiceSaveProgress");
  const progStage = $("voiceSaveStage");
  const progPct = $("voiceSavePct");
  const progFill = $("voiceSaveFill");
  const submitBtn = $("saveVoiceSubmitBtn");

  progBox.classList.remove("hidden");
  submitBtn.disabled = true;
  progStage.textContent = hasZip ? "Uploading ZIP archive..." : "Uploading reference audio...";
  progPct.textContent = "10%";
  progFill.style.width = "10%";

  try {
    const data = await new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open(method, url);
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable) {
          const pct = Math.round((ev.loaded / ev.total) * 70);
          progPct.textContent = `${pct}%`;
          progFill.style.width = `${Math.max(10, pct)}%`;
          if (pct >= 70) {
            progStage.textContent = hasZip
              ? "Extracting ZIP, converting samples & stitching master reference..."
              : "Converting & stitching 24 kHz mono WAV...";
          }
        }
      };
      xhr.onload = () => {
        try {
          const parsed = JSON.parse(xhr.responseText);
          if (xhr.status >= 200 && xhr.status < 300) resolve(parsed);
          else reject(new Error(parsed.detail || "Failed to save voice"));
        } catch {
          reject(new Error("Invalid server response"));
        }
      };
      xhr.onerror = () => reject(new Error("Network error saving voice"));
      xhr.send(fd);
    });

    progStage.textContent = "Voice profile saved!";
    progPct.textContent = "100%";
    progFill.style.width = "100%";

    state.activeVoiceId = data.id;
    setTimeout(async () => {
      progBox.classList.add("hidden");
      submitBtn.disabled = false;
      closeVoiceModal();
      await fetchVoices();
    }, 350);
  } catch (err) {
    progBox.classList.add("hidden");
    submitBtn.disabled = false;
    alert(err.message);
  }
}

async function deleteCurrentVoice() {
  const id = $("voiceIdField").value;
  if (!id || !confirm("Delete this voice profile?")) return;
  await fetch(`/api/voices/${id}`, { method: "DELETE" });
  state.activeVoiceId = "default";
  closeVoiceModal();
  await fetchVoices();
}

function showError(msg) {
  $("errorBanner").textContent = msg;
  $("errorBanner").classList.remove("hidden");
}

function hideError() {
  $("errorBanner").classList.add("hidden");
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function bindEvents() {
  $("tagTabs").addEventListener("click", (e) => {
    const tab = e.target.closest(".tab");
    if (!tab) return;
    document.querySelectorAll("#tagTabs .tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    state.activeTagCat = tab.dataset.cat;
    renderTags();
  });

  $("sampleBtn").addEventListener("click", () => {
    $("scriptInput").value =
      "<|style:whispering|>Wait, did you hear that? <|prosody:pause|><|emotion:amusement|><|sfx:laughter|>Hehe, I can't believe that actually worked!";
  });

  $("clearBtn").addEventListener("click", () => {
    $("scriptInput").value = "";
    $("scriptInput").focus();
  });

  $("pitchSlider").addEventListener("input", updateSliderLabels);
  $("speedSlider").addEventListener("input", updateSliderLabels);
  $("gainSlider").addEventListener("input", updateSliderLabels);
  if ($("tempSlider")) {
    $("tempSlider").addEventListener("input", updateSliderLabels);
    $("tempSlider").addEventListener("change", updateSliderLabels);
  }
  $("resetTuningBtn").addEventListener("click", applyVoiceDefaultsToSliders);

  $("modalPitch").addEventListener("input", updateModalSliderLabels);
  $("modalSpeed").addEventListener("input", updateModalSliderLabels);
  $("modalGain").addEventListener("input", updateModalSliderLabels);
  $("modalMaxRefSec").addEventListener("input", () => {
    $("modalMaxRefSecVal").textContent = `${$("modalMaxRefSec").value}s`;
  });

  $("generateBtn").addEventListener("click", generateSpeech);
  $("scriptInput").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      generateSpeech();
    }
  });

  $("newVoiceBtn").addEventListener("click", () => openVoiceModal(null));
  $("closeModalBtn").addEventListener("click", closeVoiceModal);
  $("cancelModalBtn").addEventListener("click", closeVoiceModal);
  $("voiceForm").addEventListener("submit", saveVoiceForm);
  $("deleteVoiceBtn").addEventListener("click", deleteCurrentVoice);
  $("recordBtn").addEventListener("click", toggleRecording);

  $("voiceAudioFile").addEventListener("change", () => {
    const files = $("voiceAudioFile").files;
    if (files && files.length > 0) {
      state.recordedBlob = null;
      state.removeAudioFlag = false;
      const names = Array.from(files).map((f) => f.name);
      $("selectedFilesHint").textContent =
        files.length === 1
          ? `Selected: ${names[0]}`
          : `Selected ${files.length} files: ${names.slice(0, 3).join(", ")}${files.length > 3 ? "..." : ""}`;
      $("selectedFilesHint").classList.remove("hidden");

      if (files.length === 1 && !files[0].name.toLowerCase().endsWith(".zip")) {
        $("combinedAudioLabel").textContent = `Preview: ${files[0].name}`;
        $("voicePreviewAudio").src = URL.createObjectURL(files[0]);
        $("existingAudioPreview").classList.remove("hidden");
      }
    }
  });

  $("removeAudioBtn").addEventListener("click", () => {
    state.recordedBlob = null;
    state.removeAudioFlag = true;
    state.modalSamples = [];
    $("voiceAudioFile").value = "";
    $("selectedFilesHint").classList.add("hidden");
    $("existingAudioPreview").classList.add("hidden");
    renderModalSamples("");
  });

  $("shutdownBtn").addEventListener("click", async () => {
    if (!confirm("Stop SGLang-Omni & Web Studio to free your RTX 5050 VRAM?")) return;
    $("shutdownBtn").disabled = true;
    $("shutdownBtn").textContent = "Stopping...";
    try {
      await fetch("/api/shutdown", { method: "POST" });
      $("serverStatus").className = "status-pill offline";
      $("serverStatusText").textContent = "Server Stopped (VRAM Freed)";
      $("gpuStatus").classList.add("hidden");
    } catch {}
  });
}

init();
