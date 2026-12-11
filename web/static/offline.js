const ui = Object.fromEntries([
  "track", "track-info", "offline-model", "offline-role", "offline-use-style", "offline-style",
  "render", "play", "seek", "position",
  "dry", "dry-value", "wet", "wet-value", "mix-status", "offline-message",
].map(id => [id, document.getElementById(id)]));
const tabs = [...document.querySelectorAll('[role="tab"]')];
let dry = null;
let wet = null;
let graph;
let playback;
let position = 0;
let seeking = false;
let playbackVersion = 0;
let importVersion = 0;
let importing = false;
let renderJob;
const sampleRate = 48000;

function selectTab(selected) {
  for (const tab of tabs) {
    const active = tab === selected;
    tab.setAttribute("aria-selected", active);
    tab.tabIndex = active ? 0 : -1;
    document.getElementById(tab.getAttribute("aria-controls")).hidden = !active;
  }
  if (selected.id === "tab-realtime") pause();
  document.dispatchEvent(new CustomEvent("mrt-tab", { detail: selected.getAttribute("aria-controls") }));
}

for (const tab of tabs) {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", event => {
    const other = tabs.find(candidate => candidate !== tab);
    const target = { ArrowRight: other, ArrowLeft: other, Home: tabs[0], End: tabs.at(-1) }[event.key];
    if (target?.focus) {
      event.preventDefault();
      selectTab(target);
      target.focus();
    }
  });
}

function message(text, error = false) {
  ui["offline-message"].textContent = text;
  ui["offline-message"].dataset.error = error;
}

function minutes(seconds) {
  const whole = Math.floor(seconds);
  return Math.floor(whole / 60) + ":" + String(whole % 60).padStart(2, "0");
}

function showPosition(at) {
  ui.seek.value = at;
  ui.position.textContent = minutes(at) + " / " + minutes(dry?.duration ?? 0);
}

function refresh() {
  ui.render.disabled = importing || (!renderJob && !dry);
  ui.render.textContent = renderJob ? "Cancel render" : "Render accompaniment";
  ui.render.dataset.running = Boolean(renderJob);
  ui.track.disabled = Boolean(renderJob);
  ui["offline-model"].disabled = Boolean(renderJob);
  ui["offline-role"].disabled = Boolean(renderJob);
  ui["offline-use-style"].disabled = Boolean(renderJob);
  ui["offline-style"].disabled = Boolean(renderJob) || !ui["offline-use-style"].checked;
  ui.play.disabled = !dry;
  ui.play.textContent = playback ? "Pause" : "Play";
  ui.seek.disabled = !dry;
  ui.wet.disabled = !wet;
  ui["mix-status"].textContent = wet ? "Input + accompaniment" : dry ? "Input only" : "Waiting for audio";
}

function pause() {
  playbackVersion++;
  if (!playback) return;
  const current = playback;
  playback = null;
  position = Math.min(dry.duration, current.offset + Math.max(0, graph.context.currentTime - current.start));
  for (const source of current.sources) source.stop();
  showPosition(position);
  refresh();
}

function updatePosition(current) {
  if (current !== playback) return;
  if (!seeking) {
    showPosition(Math.min(dry.duration, current.offset + Math.max(0, graph.context.currentTime - current.start)));
  }
  requestAnimationFrame(() => updatePosition(current));
}

function gain(name) {
  return Number(ui[name].value) / 100;
}

async function play() {
  if (!dry) return;
  const version = ++playbackVersion;
  try {
    if (!graph) {
      const context = new AudioContext({ sampleRate });
      graph = { context, dry: context.createGain(), wet: context.createGain() };
      graph.dry.connect(context.destination);
      graph.wet.connect(context.destination);
    }
    await graph.context.resume();
    if (version !== playbackVersion || document.getElementById("offline").hidden) return;
    if (position >= dry.duration) position = 0;
    const current = { offset: position, start: graph.context.currentTime + 0.02, sources: [] };
    for (const [name, buffer] of [["dry", dry], ["wet", wet]]) {
      if (!buffer) continue;
      const source = graph.context.createBufferSource();
      source.buffer = buffer;
      graph[name].gain.value = gain(name);
      source.connect(graph[name]);
      current.sources.push(source);
    }
    playback = current;
    current.sources[0].onended = () => {
      if (playback !== current) return;
      playback = null;
      position = dry.duration;
      showPosition(position);
      refresh();
    };
    for (const source of current.sources) source.start(current.start, current.offset);
    refresh();
    updatePosition(current);
  } catch (error) {
    message(error.message || "The browser could not start playback.", true);
  }
}

function decode(bytes) {
  return new OfflineAudioContext(2, 1, sampleRate).decodeAudioData(bytes);
}

function wavBlob(audio) {
  const samples = audio.length;
  const bytes = new ArrayBuffer(44 + samples * 4);
  const view = new DataView(bytes);
  function tag(offset, text) {
    for (let index = 0; index < text.length; index++) view.setUint8(offset + index, text.charCodeAt(index));
  }
  tag(0, "RIFF");
  view.setUint32(4, bytes.byteLength - 8, true);
  tag(8, "WAVE");
  tag(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 2, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 4, true);
  view.setUint16(32, 4, true);
  view.setUint16(34, 16, true);
  tag(36, "data");
  view.setUint32(40, samples * 4, true);
  const left = audio.getChannelData(0);
  const right = audio.numberOfChannels === 2 ? audio.getChannelData(1) : left;
  for (let index = 0; index < samples; index++) {
    const at = 44 + index * 4;
    view.setInt16(at, Math.max(-32768, Math.min(32767, Math.round(left[index] * 32768))), true);
    view.setInt16(at + 2, Math.max(-32768, Math.min(32767, Math.round(right[index] * 32768))), true);
  }
  return new Blob([bytes], { type: "audio/wav" });
}

ui.track.addEventListener("change", async () => {
  const file = ui.track.files[0];
  pause();
  dry = wet = null;
  position = 0;
  showPosition(0);
  const version = ++importVersion;
  importing = Boolean(file);
  refresh();
  if (!file) {
    ui["track-info"].textContent = "Choose a mono or stereo file up to 10 minutes.";
    message("");
    return;
  }
  ui["track-info"].textContent = file.name;
  message("Reading audio…");
  try {
    if (file.size > 256 * 1024 * 1024) throw new Error("Choose an audio file smaller than 256 MB.");
    const audio = await decode(await file.arrayBuffer());
    if (version !== importVersion) return;
    if (audio.numberOfChannels > 2 || !audio.length || audio.duration > 600) {
      throw new Error("Choose a mono or stereo track up to 10 minutes.");
    }
    dry = audio;
    ui.seek.max = dry.duration;
    showPosition(0);
    ui["track-info"].textContent = file.name + " · " + minutes(dry.duration) + " · " +
      (dry.numberOfChannels === 1 ? "Mono" : "Stereo");
    message("");
  } catch (error) {
    if (version === importVersion) {
      message(error.name === "EncodingError" ? "The browser could not decode this file. Try WAV, FLAC, or MP3." : error.message, true);
    }
  } finally {
    if (version === importVersion) {
      importing = false;
      refresh();
    }
  }
});

ui.render.addEventListener("click", async () => {
  if (renderJob) {
    renderJob.abort();
    return;
  }
  const prompt = ui["offline-style"].value.trim();
  const styleEnabled = ui["offline-use-style"].checked;
  if (!dry || (styleEnabled && !prompt)) {
    message("Choose an audio file and enter a style prompt or turn it off.", true);
    return;
  }
  pause();
  const job = new AbortController();
  renderJob = job;
  message("Rendering accompaniment on the Spark…");
  refresh();
  try {
    const settings = {
      type: "start", model: ui["offline-model"].value, role: ui["offline-role"].value,
      prompts: styleEnabled ? [prompt] : [],
    };
    const response = await fetch("/render", {
      method: "POST",
      headers: { "X-MRT-Settings": encodeURIComponent(JSON.stringify(settings)) },
      body: wavBlob(dry),
      signal: job.signal,
    });
    if (!response.ok) throw new Error(await response.text());
    const result = await decode(await response.arrayBuffer());
    if (job.signal.aborted) return;
    if (result.length !== dry.length) throw new Error("The accompaniment duration did not match the input.");
    pause();
    wet = result;
    position = 0;
    showPosition(0);
    message("Accompaniment ready. Press Play to hear the mix.");
  } catch (error) {
    if (job.signal.aborted) message("Render canceled.");
    else message(error.message || "Unable to reach the Spark.", true);
  } finally {
    renderJob = null;
    refresh();
  }
});

ui.play.addEventListener("click", () => playback ? pause() : play());
ui["offline-use-style"].addEventListener("change", refresh);
ui.seek.addEventListener("input", () => {
  seeking = true;
  showPosition(Number(ui.seek.value));
});
ui.seek.addEventListener("change", () => {
  const at = Number(ui.seek.value);
  const resume = Boolean(playback);
  pause();
  position = at;
  seeking = false;
  showPosition(position);
  if (resume) play();
});
for (const name of ["dry", "wet"]) {
  ui[name].addEventListener("input", () => {
    ui[name + "-value"].value = ui[name].value + "%";
    if (graph) graph[name].gain.setTargetAtTime(gain(name), graph.context.currentTime, 0.02);
  });
}
window.addEventListener("pagehide", () => { pause(); renderJob?.abort(); });
