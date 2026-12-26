const form = document.getElementById("upload-form");
const fileInput = document.getElementById("video-input");
const dropzone = document.getElementById("dropzone");
const selectedFileLabel = document.getElementById("selected-file");
const startBtn = document.getElementById("start-btn");
const stopBtn = document.getElementById("stop-btn");
const progressBar = document.getElementById("process-progress");
const progressText = document.getElementById("progress-text");
const statusMessage = document.getElementById("status-message");
const sourcePreview = document.getElementById("source-preview");
const videoFeed = document.getElementById("video-feed");
const videoPlaceholder = document.getElementById("video-placeholder");
const playerControls = document.getElementById("player-controls");
const playPauseBtn = document.getElementById("play-pause-btn");
const frameSlider = document.getElementById("frame-slider");
const playbackFrameLabel = document.getElementById("playback-frame-label");
const frameCounter = document.getElementById("frame-counter");
const fpsBadge = document.getElementById("fps-badge");
const vehicleCounter = document.getElementById("vehicle-counter");
const detectionsBody = document.getElementById("detections-body");

let activeJobId = null;
let pollTimer = null;
let previewObjectUrl = null;

let jobDone = false;
let jobPaused = false;
let availableFrames = 0;
let currentPlaybackFrame = 0;
let playbackFps = 15;
let isPlayingBack = false;
let playbackTimer = null;

function setStatus(message, state = "info") {
  statusMessage.textContent = message;
  statusMessage.dataset.state = state;
}

function stopAnnotatedPlayback() {
  isPlayingBack = false;
  if (playbackTimer) {
    clearTimeout(playbackTimer);
    playbackTimer = null;
  }
}

function updateSliderProgressVar() {
  const max = Number(frameSlider.max) || 1;
  const val = Number(frameSlider.value) || 1;
  const pct = max > 1 ? ((val - 1) / (max - 1)) * 100 : 100;
  frameSlider.style.setProperty("--progress", `${pct}%`);
}

function updatePlayerControlsUI() {
  if (!activeJobId) {
    playerControls.hidden = true;
    return;
  }
  playerControls.hidden = false;
  frameSlider.max = String(Math.max(1, availableFrames));
  frameSlider.disabled = availableFrames < 1;

  if (!jobDone) {
    playPauseBtn.textContent = jobPaused ? "Play" : "Pause";
    playPauseBtn.setAttribute("aria-pressed", String(jobPaused));
    playPauseBtn.disabled = false;
    if (!jobPaused) {
      currentPlaybackFrame = availableFrames;
    }
  } else {
    playPauseBtn.textContent = isPlayingBack ? "Pause" : "Play";
    playPauseBtn.setAttribute("aria-pressed", String(isPlayingBack));
    playPauseBtn.disabled = availableFrames < 1;
  }

  if (availableFrames > 0) {
    const shownFrame = Math.min(Math.max(1, currentPlaybackFrame || availableFrames), availableFrames);
    frameSlider.value = String(shownFrame);
    playbackFrameLabel.textContent = `Frame ${shownFrame} / ${availableFrames}`;
    frameSlider.setAttribute("aria-valuetext", `Frame ${shownFrame} of ${availableFrames}`);
  } else {
    frameSlider.value = "1";
    playbackFrameLabel.textContent = "Frame 0 / 0";
  }
  updateSliderProgressVar();
}

function showSourceVideoPreview(file) {
  stopAnnotatedPlayback();
  activeJobId = null;
  playerControls.hidden = true;
  videoFeed.hidden = true;
  videoFeed.removeAttribute("src");

  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = null;
  }

  if (!file) {
    sourcePreview.hidden = true;
    sourcePreview.removeAttribute("src");
    videoPlaceholder.hidden = false;
    selectedFileLabel.textContent = "No file selected yet.";
    return;
  }

  const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
  selectedFileLabel.textContent = `Selected: ${file.name} (${sizeMb} MB)`;

  previewObjectUrl = URL.createObjectURL(file);
  sourcePreview.src = previewObjectUrl;
  sourcePreview.hidden = false;
  videoPlaceholder.hidden = true;
  setStatus(`Previewing ${file.name}. Use the video controls to play/pause, or click Start Processing.`, "info");
}

function showAnnotatedFrame(index) {
  if (!activeJobId || availableFrames < 1) {
    return;
  }
  const clamped = Math.min(Math.max(1, index), availableFrames);
  currentPlaybackFrame = clamped;
  videoFeed.src = `/api/frame/${activeJobId}?index=${clamped}`;
  videoFeed.hidden = false;
  sourcePreview.hidden = true;
  videoPlaceholder.hidden = true;
  updatePlayerControlsUI();
}

function scheduleNextPlaybackFrame() {
  if (!isPlayingBack || !jobDone || !activeJobId) {
    return;
  }
  const delayMs = Math.max(16, Math.round(1000 / Math.max(5, Math.min(60, playbackFps))));
  playbackTimer = setTimeout(() => {
    if (!isPlayingBack) {
      return;
    }
    if (currentPlaybackFrame >= availableFrames) {
      isPlayingBack = false;
      updatePlayerControlsUI();
      return;
    }
    const nextFrame = currentPlaybackFrame + 1;
    currentPlaybackFrame = nextFrame;
    const img = new Image();
    img.onload = () => {
      if (!isPlayingBack) {
        return;
      }
      videoFeed.src = img.src;
      updatePlayerControlsUI();
      scheduleNextPlaybackFrame();
    };
    img.onerror = () => {
      isPlayingBack = false;
      updatePlayerControlsUI();
    };
    img.src = `/api/frame/${activeJobId}?index=${nextFrame}`;
  }, delayMs);
}

function renderDetections(detections) {
  detectionsBody.replaceChildren();
  vehicleCounter.textContent = `${detections.length} vehicle${detections.length === 1 ? "" : "s"}`;

  if (detections.length === 0) {
    const row = document.createElement("tr");
    row.className = "empty-row";
    const cell = document.createElement("td");
    cell.colSpan = 5;
    cell.textContent = "No vehicles detected yet.";
    row.appendChild(cell);
    detectionsBody.appendChild(row);
    return;
  }

  for (const item of detections) {
    const row = document.createElement("tr");

    const idHeader = document.createElement("th");
    idHeader.scope = "row";
    idHeader.textContent = `#${item.track_id}`;

    const vehicleCell = document.createElement("td");
    vehicleCell.textContent = item.vehicle;

    const plateCell = document.createElement("td");
    if (item.plate) {
      const chip = document.createElement("span");
      chip.className = "plate-chip";
      chip.textContent = item.plate;
      plateCell.appendChild(chip);
    } else {
      plateCell.textContent = jobDone ? "—" : "Scanning...";
    }

    const confCell = document.createElement("td");
    confCell.textContent = item.plate ? `${item.confidence}%` : "—";

    const frameCell = document.createElement("td");
    frameCell.textContent = String(item.last_frame);

    row.append(idHeader, vehicleCell, plateCell, confCell, frameCell);
    detectionsBody.appendChild(row);
  }
}

function setRunningUi(isRunning) {
  startBtn.disabled = isRunning;
  stopBtn.hidden = !isRunning;
  if (isRunning) {
    progressBar.removeAttribute("value");
    progressText.textContent = "Starting...";
  }
}

async function pollStatus(jobId) {
  try {
    const res = await fetch(`/api/status/${jobId}`);
    if (!res.ok) {
      throw new Error("Could not read processing status.");
    }
    const data = await res.json();

    availableFrames = data.processed_frames;
    playbackFps = data.fps || 15;
    jobPaused = Boolean(data.paused);
    jobDone = Boolean(data.done);

    frameCounter.textContent = data.total_frames
      ? `${data.processed_frames} / ${data.total_frames} frames`
      : `${data.processed_frames} frames`;
    if (typeof data.actual_fps === "number") {
      const dev = data.device ? ` · ${data.device}` : "";
      fpsBadge.textContent = `${data.actual_fps.toFixed(1)} fps (target 60${dev})`;
    }

    if (data.total_frames > 0 && data.processed_frames > 0) {
      progressBar.value = data.progress_percent;
      progressText.textContent = `${data.progress_percent}%`;
    }

    renderDetections(data.detections);

    if (jobDone) {
      clearInterval(pollTimer);
      pollTimer = null;
      setRunningUi(false);

      if (data.status === "error") {
        setStatus(`Error: ${data.error}`, "error");
        updatePlayerControlsUI();
        return;
      }

      progressBar.value = data.status === "done" ? 100 : data.progress_percent;
      progressText.textContent = `${progressBar.value}%`;

      if (availableFrames > 0) {
        currentPlaybackFrame = availableFrames;
        showAnnotatedFrame(availableFrames);
      }

      const platesFound = data.detections.filter((d) => d.plate).length;
      const fpsText = data.actual_fps ? ` at ${data.actual_fps.toFixed(1)} fps (${data.device || "CPU"})` : "";
      if (data.status === "stopped") {
        setStatus(`Stopped early${fpsText}. Detected ${data.detections.length} vehicle(s), ${platesFound} plate(s).`, "info");
      } else {
        setStatus(`Complete${fpsText}! Detected ${data.detections.length} vehicle(s), recognized ${platesFound} plate(s). Use Play/Pause or scrub frames below.`, "success");
      }
      return;
    }

    if (jobPaused) {
      setStatus(`Paused at frame ${availableFrames}. Click Play to resume processing.`, "info");
    }
    updatePlayerControlsUI();
  } catch (err) {
    clearInterval(pollTimer);
    pollTimer = null;
    setRunningUi(false);
    setStatus(`Error: ${err.message}`, "error");
  }
}

playPauseBtn.addEventListener("click", async () => {
  if (!activeJobId) {
    return;
  }

  if (!jobDone) {
    playPauseBtn.disabled = true;
    if (jobPaused) {
      await fetch(`/api/control/${activeJobId}/resume`, { method: "POST" });
      jobPaused = false;
      videoFeed.src = `/api/stream/${activeJobId}?t=${Date.now()}`;
      setStatus("Resumed live video processing...", "info");
    } else {
      await fetch(`/api/control/${activeJobId}/pause`, { method: "POST" });
      jobPaused = true;
      if (availableFrames > 0) {
        showAnnotatedFrame(availableFrames);
      }
      setStatus(`Paused at frame ${availableFrames}. Click Play to resume processing.`, "info");
    }
    updatePlayerControlsUI();
    return;
  }

  if (availableFrames < 1) {
    return;
  }

  if (isPlayingBack) {
    stopAnnotatedPlayback();
    updatePlayerControlsUI();
  } else {
    if (currentPlaybackFrame >= availableFrames || currentPlaybackFrame < 1) {
      currentPlaybackFrame = 1;
      showAnnotatedFrame(1);
    }
    isPlayingBack = true;
    updatePlayerControlsUI();
    scheduleNextPlaybackFrame();
  }
});

frameSlider.addEventListener("input", async () => {
  const chosenFrame = Number(frameSlider.value);
  if (!activeJobId || availableFrames < 1) {
    return;
  }

  if (!jobDone && !jobPaused) {
    await fetch(`/api/control/${activeJobId}/pause`, { method: "POST" });
    jobPaused = true;
    setStatus(`Paused at frame ${chosenFrame}. Click Play to resume processing.`, "info");
  }

  stopAnnotatedPlayback();
  showAnnotatedFrame(chosenFrame);
});

fileInput.addEventListener("change", () => {
  showSourceVideoPreview(fileInput.files[0]);
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("is-dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("is-dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("is-dragover");
  const dropped = e.dataTransfer?.files?.[0];
  if (dropped) {
    const dt = new DataTransfer();
    dt.items.add(dropped);
    fileInput.files = dt.files;
    showSourceVideoPreview(dropped);
  }
});

stopBtn.addEventListener("click", async () => {
  if (!activeJobId) {
    return;
  }
  stopBtn.disabled = true;
  await fetch(`/api/control/${activeJobId}/stop`, { method: "POST" });
  setStatus("Stopping after current frame...", "info");
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = fileInput.files[0];
  if (!file) {
    setStatus("Please select a video file first.", "error");
    fileInput.focus();
    return;
  }

  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  stopAnnotatedPlayback();
  sourcePreview.pause();
  sourcePreview.hidden = true;

  jobDone = false;
  jobPaused = false;
  availableFrames = 0;
  currentPlaybackFrame = 0;

  setRunningUi(true);
  stopBtn.disabled = false;
  renderDetections([]);
  frameCounter.textContent = "0 frames";
  fpsBadge.textContent = "0.0 fps (target 60)";
  setStatus(`Uploading ${file.name}...`, "info");

  const body = new FormData();
  body.append("video", file);

  try {
    const res = await fetch("/api/process", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Upload failed.");
    }

    activeJobId = data.job_id;
    videoFeed.src = `/api/stream/${activeJobId}`;
    videoFeed.hidden = false;
    videoPlaceholder.hidden = true;
    updatePlayerControlsUI();
    setStatus(`Processing ${data.filename}...`, "info");

    pollTimer = setInterval(() => pollStatus(activeJobId), 200);
    pollStatus(activeJobId);
  } catch (err) {
    setRunningUi(false);
    setStatus(`Error: ${err.message}`, "error");
  }
});
