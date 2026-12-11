import { frameBytes, sampleRate } from "./wav.js";

const blockSeconds = 0.04;
const maxBlocks = 10 * 60 / blockSeconds;
const headerBytes = 4;

export class LiveRecording {
  constructor() {
    this.button = document.getElementById("record");
    this.status = document.getElementById("record-status");
    this.panel = document.getElementById("last-take");
    this.info = document.getElementById("take-info");
    this.player = document.getElementById("take-player");
    this.downloads = Object.fromEntries(["mix", "input", "accompaniment"].map(name =>
      [name, document.getElementById("take-" + name)]
    ));
    this.urls = [];
    this.live = false;
    this.exporting = false;
    this.ahead = new Map();
    this.button.addEventListener("click", () => {
      if (this.take) this.finish();
      else if (this.live && !this.exporting) {
        this.player.pause();
        this.take = { blocks: [], pending: new Map(), open: true };
        this.status.textContent = "Recording · 0:00";
        this.refresh();
      }
    });
  }

  setLive(live) {
    this.live = live;
    this.refresh();
  }

  startStream(lead) {
    this.outputLead = lead;
    this.nextInput = 0;
    this.ahead.clear();
  }

  refresh() {
    const active = Boolean(this.take?.open);
    const saving = Boolean(this.take && !active) || this.exporting;
    this.button.disabled = !this.live || saving;
    this.button.dataset.running = active;
    this.button.textContent = active ? "Stop recording" : saving ? "Saving…" : "Record";
  }

  capture(sequence, packet) {
    this.nextInput = (sequence + 1) >>> 0;
    const accompaniment = this.ahead.get(sequence);
    this.ahead.delete(sequence);
    if (!this.take?.open) return;
    const block = { input: new Uint8Array(packet, headerBytes), accompaniment };
    this.take.blocks.push(block);
    if (!accompaniment && sequence >= this.outputLead) this.take.pending.set(sequence, block);
    const count = this.take.blocks.length;
    const seconds = Math.floor(count * blockSeconds);
    if (count % 25 === 0) {
      this.status.textContent = "Recording · " + Math.floor(seconds / 60) + ":" +
        String(seconds % 60).padStart(2, "0");
    }
    if (count === maxBlocks) this.finish();
  }

  receive(sequence, packet) {
    const block = this.take?.pending.get(sequence);
    if (!block) {
      // Keep just the audio for inputs the worklet has yet to capture.
      if (((sequence - this.nextInput) >>> 0) < this.outputLead) {
        this.ahead.set(sequence, new Uint8Array(packet.slice(headerBytes)));
      }
      return;
    }
    block.accompaniment = new Uint8Array(packet.slice(headerBytes));
    this.take.pending.delete(sequence);
    if (!this.take.open && this.take.pending.size === 0) this.finish();
  }

  finish(disconnected = false) {
    const take = this.take;
    if (!take) return;
    take.open = false;
    this.refresh();
    if (!disconnected && take.pending.size) {
      this.status.textContent = "Waiting for the last accompaniment blocks…";
      return;
    }
    this.take = undefined;
    if (!take.blocks.length) {
      this.status.textContent = "No audio captured";
      this.refresh();
      return;
    }

    this.exporting = true;
    this.status.textContent = "Preparing WAV files…";
    this.refresh();
    const missing = take.pending.size;
    const seconds = take.blocks.reduce((bytes, block) => bytes + block.input.byteLength, 0) / (sampleRate * frameBytes);
    let worker;
    const failed = () => {
      this.status.textContent = "Could not prepare WAV files";
      this.exporting = false;
      worker?.terminate();
      this.refresh();
    };
    try {
      worker = new Worker("/static/recording-worker.js", { type: "module" });
    } catch {
      failed();
      return;
    }
    worker.onmessage = ({ data }) => {
      const oldUrls = this.urls;
      this.urls = Object.entries(data).map(([name, blob]) => {
        const url = URL.createObjectURL(blob);
        this.downloads[name].href = url;
        if (name === "mix") this.player.src = url;
        return url;
      });
      for (const url of oldUrls) URL.revokeObjectURL(url);
      this.info.textContent = seconds.toFixed(1) + " s · Stereo";
      this.panel.hidden = false;
      this.status.textContent = missing
        ? "Take ready · " + (missing * blockSeconds).toFixed(2) + " s of accompaniment missing at the end"
        : "Take ready";
      this.exporting = false;
      worker.terminate();
      this.refresh();
    };
    worker.onerror = failed;
    const buffers = [];
    for (const block of take.blocks) {
      buffers.push(block.input.buffer);
      if (block.accompaniment) buffers.push(block.accompaniment.buffer);
    }
    try {
      worker.postMessage(take.blocks, buffers);
    } catch {
      failed();
    }
  }

  async setOutput(id) {
    if (typeof this.player.setSinkId === "function") await this.player.setSinkId(id);
  }
}
