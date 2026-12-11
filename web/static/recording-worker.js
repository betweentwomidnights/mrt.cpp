import { frameBytes, stereoWav } from "./wav.js";

self.onmessage = ({ data: blocks }) => {
  const blockBytes = blocks[0].input.byteLength;
  const silence = new Uint8Array(blockBytes);
  const input = [];
  const accompaniment = [];
  const mix = [];
  for (const block of blocks) {
    const wet = block.accompaniment ?? silence;
    input.push(block.input);
    accompaniment.push(wet);
    const drySamples = new DataView(block.input.buffer, block.input.byteOffset, blockBytes);
    const wetSamples = new DataView(wet.buffer, wet.byteOffset, blockBytes);
    const mixed = new DataView(new ArrayBuffer(blockBytes));
    for (let byte = 0; byte < blockBytes; byte += 2) {
      mixed.setInt16(byte, Math.round((drySamples.getInt16(byte, true) + wetSamples.getInt16(byte, true)) / 2), true);
    }
    mix.push(mixed);
  }
  const frames = blocks.length * blockBytes / frameBytes;
  self.postMessage({
    mix: stereoWav(mix, frames),
    input: stereoWav(input, frames),
    accompaniment: stereoWav(accompaniment, frames),
  });
};
