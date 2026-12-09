// The microphone, as 20 ms frames of 16 kHz 16-bit little-endian PCM.
//
// The audio context runs at the device's rate (usually 48 kHz), so each output sample is the
// average of the input samples it covers: a cheap low-pass against aliasing, as audio.py does.
class Capture16k extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000; // input samples per output sample
    this.carry = 0;
    this.sum = 0;
    this.count = 0;
    this.frame = new DataView(new ArrayBuffer(640)); // 320 samples = 20 ms
    this.filled = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    for (let i = 0; i < channel.length; i++) {
      this.sum += channel[i];
      this.count += 1;
      this.carry += 1;
      if (this.carry >= this.step) {
        this.carry -= this.step;
        const value = Math.max(-1, Math.min(1, this.sum / this.count));
        this.frame.setInt16(this.filled * 2, value < 0 ? value * 0x8000 : value * 0x7fff, true);
        this.sum = 0;
        this.count = 0;
        this.filled += 1;
        if (this.filled === 320) {
          this.port.postMessage(this.frame.buffer.slice(0));
          this.filled = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("capture-16k", Capture16k);
