const framesPerBlock = 1920;
const headerBytes = 4;
const packetBytes = headerBytes + framesPerBlock * 4;

class DuplexProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.sequence = 0;
    this.offset = 0;
    this.active = false;
    this.underruns = 0;
    this.queue = new Map();
    this.playback = null;
    this.capture = new DataView(new ArrayBuffer(packetBytes));
    this.inputPeak = 0;
    this.outputPeak = 0;
    this.port.onmessage = ({ data }) => {
      if (data.type === "start") {
        this.offset = 0;
        this.inputPeak = 0;
        this.delay = data.playbackBlocks;
        this.outputLead = data.outputLead;
        this.active = true;
      } else if (data.type === "audio" && data.packet.byteLength === packetBytes) {
        const block = new DataView(data.packet);
        const sequence = block.getUint32(0, true);
        const playing = this.sequence - this.delay;
        if (sequence > playing || (sequence === playing && this.offset === 0)) {
          this.queue.set(sequence, block);
          this.headroomFrames = (sequence - playing) * framesPerBlock - this.offset;
        }
      }
    };
  }

  process(inputs, outputs) {
    const [inputLeft, inputRight = inputLeft] = inputs[0];
    const [outputLeft, outputRight] = outputs[0];
    for (let i = 0; i < outputLeft.length; i++) {
      const left = inputLeft?.[i] ?? 0;
      const right = inputRight?.[i] ?? 0;
      this.inputPeak = Math.max(this.inputPeak, Math.abs(left), Math.abs(right));
      if (!this.active) {
        if (++this.offset === framesPerBlock) {
          this.port.postMessage({ inputPeak: this.inputPeak });
          this.offset = 0;
          this.inputPeak = 0;
        }
        continue;
      }

      const offset = this.offset;
      if (!offset) {
        const playing = this.sequence - this.delay;
        this.playback = this.queue.get(playing);
        this.queue.delete(playing);
        if (playing >= this.outputLead && !this.playback) this.underruns++;
      }
      const byte = headerBytes + offset * 4;
      this.capture.setInt16(byte, this.toPcm(left), true);
      this.capture.setInt16(byte + 2, this.toPcm(right), true);
      const wetLeft = this.playback ? this.playback.getInt16(byte, true) / 32768 : 0;
      const wetRight = this.playback ? this.playback.getInt16(byte + 2, true) / 32768 : 0;
      outputLeft[i] = wetLeft;
      outputRight[i] = wetRight;
      this.outputPeak = Math.max(this.outputPeak, Math.abs(wetLeft), Math.abs(wetRight));

      if (++this.offset === framesPerBlock) {
        this.capture.setUint32(0, this.sequence++, true);
        const packet = this.capture.buffer;
        this.port.postMessage({
          packet, inputPeak: this.inputPeak, outputPeak: this.outputPeak, underruns: this.underruns,
          headroom: this.headroomFrames === undefined ? null : 1000 * this.headroomFrames / sampleRate,
        }, [packet]);
        this.capture = new DataView(new ArrayBuffer(packetBytes));
        this.offset = 0;
        this.inputPeak = 0;
        this.outputPeak = 0;
      }
    }
    return true;
  }

  toPcm(sample) {
    return Math.max(-32768, Math.min(32767, Math.round(sample * 32768)));
  }
}

registerProcessor("mrt-duplex", DuplexProcessor);
