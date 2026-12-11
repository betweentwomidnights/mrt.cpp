import { LiveRecording } from "./recording.js";

const ui = Object.fromEntries([
  "connection", "transport", "input", "output", "buffer", "volume", "volume-value", "devices",
  "test-input", "input-monitor", "input-monitor-value",
  "model", "role", "use-style", "style-a", "style-b", "mix", "mix-value", "input-level", "output-level",
  "roundtrip", "browser-delay", "playout-hold", "device-latency", "underruns", "message",
].map(id => [id, document.getElementById(id)]));

const media = navigator.mediaDevices;
const canSelectOutput = typeof window.AudioContext?.prototype.setSinkId === "function";
const setup = document.querySelectorAll(".setup");
const recording = new LiveRecording();
let session = null;
let online = false;
let checkingDevices = false;

function status(state, label, message = "", error = false) {
  ui.connection.dataset.state = state;
  ui.connection.lastElementChild.textContent = label;
  ui.message.textContent = message;
  ui.message.dataset.error = error;
}

function buttons() {
  const configuring = Boolean(session) || checkingDevices;
  const streaming = session && !session.testing;
  for (const field of setup) field.disabled = configuring;
  const styleEnabled = ui["use-style"].checked;
  ui["style-a"].disabled = ui["style-b"].disabled = configuring || !styleEnabled;
  ui.devices.disabled = Boolean(session) || checkingDevices || !media;
  ui["test-input"].disabled = Boolean(streaming) || checkingDevices || !media || !window.AudioContext;
  ui["test-input"].textContent = session?.testing ? "Stop test" : "Test input";
  ui.output.disabled = !canSelectOutput;
  ui.transport.disabled = !streaming && (!online || !media || !window.AudioContext || checkingDevices);
  ui.transport.dataset.running = Boolean(streaming);
  ui.transport.textContent = streaming ? (session.live ? "Stop session" : "Cancel") : "Start session";
  ui.mix.disabled = !styleEnabled || !ui["style-b"].value.trim();
  recording.setLive(Boolean(session?.live));
}

async function checkConnection() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error();
    const health = await response.json();
    online = health.service === "mrt-live";
    if (!online) throw new Error();
    if (health.models) {
      for (const select of document.querySelectorAll("[data-model]")) {
        const selected = select.value;
        select.replaceChildren(...health.models.map(({ id, label }) => new Option(label, id)));
        if (health.models.some(({ id }) => id === selected)) select.value = selected;
      }
    }
    if (!session && media) status("ready", health.busy ? "Spark busy" : "Spark online");
  } catch {
    online = false;
    if (!session) status("error", "Spark unavailable", "Check that the SSH tunnel and container are running.", true);
  }
  buttons();
}

function fillDevices(select, list, unnamed) {
  const selected = select.value;
  select.replaceChildren(new Option("System default", ""));
  for (const device of list) {
    if (device.deviceId && device.deviceId !== "default") {
      select.add(new Option(device.label || unnamed + " " + select.options.length, device.deviceId));
    }
  }
  select.value = [...select.options].some(option => option.value === selected) ? selected : "";
}

async function refreshDevices() {
  if (!media) return;
  const devices = await media.enumerateDevices();
  fillDevices(ui.input, devices.filter(device => device.kind === "audioinput"), "Input");
  fillDevices(ui.output, devices.filter(device => device.kind === "audiooutput"), "Output");
}

function microphone(deviceId) {
  const audio = {
    channelCount: { ideal: 2 },
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
  };
  if (deviceId) audio.deviceId = { exact: deviceId };
  return media.getUserMedia({ audio });
}

function releaseTracks(stream) {
  for (const track of stream?.getTracks() ?? []) track.stop();
}

ui.devices.addEventListener("click", async () => {
  checkingDevices = true;
  buttons();
  let stream;
  try {
    stream = await microphone("");
    await refreshDevices();
    status("ready", "Devices available");
  } catch (error) {
    status("error", "Cannot list devices", error.message, true);
  } finally {
    releaseTracks(stream);
    checkingDevices = false;
    buttons();
  }
});

function stop(current, reason = "") {
  if (session !== current) return;
  session = null;
  recording.finish(true);
  if (current.socket?.readyState < WebSocket.CLOSING) current.socket.close();
  releaseTracks(current.stream);
  if (current.context && current.context.state !== "closed") {
    current.context.close().catch(console.error);
  }
  ui["input-level"].value = 0;
  ui["output-level"].value = 0;
  if (reason) {
    status("error", current.testing ? "Input test ended" : "Session ended", reason, true);
  } else {
    status(online ? "ready" : "error", online ? "Spark online" : "Spark unavailable");
  }
  buttons();
}

function mixValue() {
  const percent = Number(ui.mix.value);
  ui["mix-value"].value = (100 - percent) + "% A · " + percent + "% B";
  return percent / 100;
}

function capture(current, data) {
  if (session !== current) return;
  ui["input-level"].value = data.inputPeak;
  if (!data.packet || !current.live || current.socket.readyState !== WebSocket.OPEN) return;
  if (current.pending.size >= 8) {
    stop(current, "Audio fell more than eight blocks behind. Start a fresh session.");
    return;
  }
  const mix = Number(ui.mix.value) / 100;
  if (current.hasBlend && mix !== current.mix) {
    current.socket.send(JSON.stringify({ type: "mix", value: mix }));
    current.mix = mix;
  }
  const sequence = new DataView(data.packet).getUint32(0, true);
  current.pending.set(sequence, performance.now());
  current.socket.send(data.packet);
  recording.capture(sequence, data.packet);
  ui["output-level"].value = data.outputPeak;
  if (data.headroom !== null) {
    current.headroom = current.headroom === undefined ? data.headroom : .9 * current.headroom + .1 * data.headroom;
    ui["playout-hold"].textContent = current.headroom.toFixed(1) + " ms";
  }
  ui.underruns.textContent = data.underruns;
}

function updateOutputLatency(context) {
  const seconds = context.baseLatency + context.outputLatency;
  ui["device-latency"].textContent = Number.isFinite(seconds) ? (seconds * 1000).toFixed(1) + " ms" : "—";
}

function connect(current, config) {
  const url = new URL("/stream", location.href);
  url.protocol = "ws:";
  const socket = new WebSocket(url);
  current.socket = socket;
  socket.binaryType = "arraybuffer";
  socket.onopen = () => socket.send(JSON.stringify(config));
  socket.onerror = () => stop(current, "The Spark audio connection failed. Check the tunnel or close another active session.");
  socket.onclose = () => stop(current, "The Spark audio connection closed.");
  socket.onmessage = ({ data }) => {
    if (session !== current) return;
    if (typeof data === "string") {
      const event = JSON.parse(data);
      if (event.type === "loading") status("loading", "Warming up MRT3");
      if (event.type === "error") stop(current, event.message);
      if (event.type === "ready") {
        current.live = true;
        current.outputLead = event.outputLead ?? 0;
        const playbackBlocks = Math.max(Number(ui.buffer.value), 2 - current.outputLead);
        recording.startStream(current.outputLead);
        current.node.port.postMessage({ type: "start", outputLead: current.outputLead, playbackBlocks });
        ui["browser-delay"].textContent = playbackBlocks * 40 + " ms";
        updateOutputLatency(current.context);
        status("live", "Live on Spark");
        buttons();
      }
    } else {
      if (data.byteLength !== 7684) {
        stop(current, "The Spark returned an invalid audio block.");
        return;
      }
      const sequence = new DataView(data).getUint32(0, true);
      const sent = current.pending.get(sequence);
      if (sent === undefined) {
        stop(current, "The Spark returned an unexpected audio block.");
        return;
      }
      current.pending.delete(sequence);
      const elapsed = performance.now() - sent;
      current.rtt = current.rtt === undefined ? elapsed : 0.9 * current.rtt + 0.1 * elapsed;
      ui.roundtrip.textContent = current.rtt.toFixed(1) + " ms";
      const target = (sequence + current.outputLead) >>> 0;
      recording.receive(target, data);
      new DataView(data).setUint32(0, target, true);
      current.node.port.postMessage({ type: "audio", packet: data }, [data]);
    }
  };
}

async function openInput(current) {
  const device = ui.input.value;
  const context = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" });
  current.context = context;
  if (context.sampleRate !== 48000) throw new Error("The browser could not start a 48 kHz audio context.");
  await context.resume();
  if (session !== current) return;
  current.stream = await microphone(device);
  if (session !== current) {
    releaseTracks(current.stream);
    return;
  }
  current.stream.getAudioTracks()[0].addEventListener("ended", () => stop(current, "The input device was disconnected."));
  await refreshDevices();
  if (session !== current) return;
  if (!current.testing && canSelectOutput && ui.output.value) await context.setSinkId(ui.output.value);
  await context.audioWorklet.addModule("/static/duplex.js");
  if (session !== current) return;
  const node = new AudioWorkletNode(context, "mrt-duplex", {
    outputChannelCount: [2],
  });
  current.node = node;
  node.port.onmessage = ({ data }) => capture(current, data);
  node.onprocessorerror = () => stop(current, "The browser audio processor stopped.");
  const source = context.createMediaStreamSource(current.stream);
  source.connect(node);
  if (current.testing) {
    node.connect(context.destination);
    return;
  }
  current.wetGain = context.createGain();
  current.wetGain.gain.value = Number(ui.volume.value) / 100;
  node.connect(current.wetGain).connect(context.destination);
  current.dryGain = context.createGain();
  current.dryGain.gain.value = Number(ui["input-monitor"].value) / 100;
  source.connect(current.dryGain).connect(context.destination);
}

async function start() {
  if (session && !session.testing) return;
  const styleEnabled = ui["use-style"].checked;
  const promptA = ui["style-a"].value.trim();
  if (styleEnabled && !promptA) {
    status("error", "Style A required", "Enter a prompt for Style A.", true);
    return;
  }
  const prompts = styleEnabled ? [promptA, ui["style-b"].value.trim()].filter(Boolean) : [];
  const config = {
    type: "start", model: ui.model.value, role: ui.role.value, prompts, mix: mixValue(), earlyOutput: true,
  };
  const current = { live: false, pending: new Map(), hasBlend: prompts.length === 2, mix: config.mix };
  if (session) stop(session);
  recording.player.pause();
  session = current;
  status("loading", "Opening audio devices");
  buttons();
  for (const field of ["roundtrip", "browser-delay", "playout-hold", "device-latency", "underruns"]) {
    ui[field].textContent = "—";
  }

  try {
    await openInput(current);
    if (session === current) connect(current, config);
  } catch (error) {
    stop(current, error.message);
  }
}

ui["test-input"].addEventListener("click", async () => {
  if (session) {
    if (session.testing) stop(session);
    return;
  }
  const current = { testing: true };
  session = current;
  status("loading", "Opening input");
  buttons();
  try {
    await openInput(current);
    if (session === current) status("ready", "Testing input");
  } catch (error) {
    stop(current, error.message);
  }
});
ui.transport.addEventListener("click", () => session && !session.testing ? stop(session) : start());
ui["use-style"].addEventListener("change", buttons);
ui["style-b"].addEventListener("input", buttons);
ui.mix.addEventListener("input", mixValue);
for (const [control, gain] of [["volume", "wetGain"], ["input-monitor", "dryGain"]]) {
  ui[control].addEventListener("input", () => {
    ui[control + "-value"].value = ui[control].value + "%";
    session?.[gain]?.gain.setTargetAtTime(Number(ui[control].value) / 100, session.context.currentTime, 0.02);
  });
}
ui.output.addEventListener("change", async () => {
  const context = session?.testing ? null : session?.context;
  try {
    if (context && canSelectOutput) {
      await context.setSinkId(ui.output.value);
      updateOutputLatency(context);
    }
    await recording.setOutput(ui.output.value);
  } catch (error) {
    if (context && canSelectOutput) ui.output.value = context.sinkId;
    ui.message.textContent = error.message;
  }
});
window.addEventListener("pagehide", () => { if (session) stop(session); });
media?.addEventListener("devicechange", () => refreshDevices().catch(console.error));
document.addEventListener("mrt-tab", ({ detail }) => {
  if (detail === "offline") {
    recording.player.pause();
    if (session) stop(session);
  }
  if (detail === "realtime" && media && !session) checkConnection();
});
refreshDevices().catch(console.error);
checkConnection();
if (media && window.AudioContext) {
  setInterval(() => { if (!session && !online) checkConnection(); }, 5000);
} else {
  status("error", "Browser audio unavailable", "Open MRT3 Live at its localhost address in a browser with Web Audio.", true);
  buttons();
}
