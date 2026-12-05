/* Kelvra Voice HUD capture worklet.
 * Downmixes the microphone to mono, resamples to 16 kHz (box-filter
 * decimation, which is enough for speech recognition) and posts 16-bit
 * little-endian PCM frames of `frameSamples` samples (default 1600 = 100 ms)
 * to the main thread as transferable ArrayBuffers.
 * Messages in:  {type: "flush"} posts the partial frame, then {type: "flushed"}.
 * Messages out: ArrayBuffer (one PCM16 LE frame) | {type: "flushed"}.
 */
class KelvraPcm16kProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = (options && options.processorOptions) || {};
    this.targetRate = o.targetRate || 16000;
    this.frameSamples = o.frameSamples || 1600;
    // `sampleRate` is the AudioWorkletGlobalScope context rate.
    this.ratio = Math.max(1, sampleRate / this.targetRate);
    this.phase = 0;
    this.acc = 0;
    this.accN = 0;
    this.out = new Int16Array(this.frameSamples);
    this.outN = 0;
    this.port.onmessage = (e) => {
      const d = e.data;
      if (d && d.type === "flush") {
        this.emit();
        this.port.postMessage({ type: "flushed" });
      }
    };
  }

  push(v) {
    const s = v > 1 ? 1 : v < -1 ? -1 : v;
    this.out[this.outN++] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
    if (this.outN >= this.frameSamples) this.emit();
  }

  emit() {
    if (this.outN === 0) return;
    // Int16Array is little-endian on every platform browsers ship on.
    const buf = this.out.slice(0, this.outN).buffer;
    this.outN = 0;
    this.port.postMessage(buf, [buf]);
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0]) return true;
    const ch0 = input[0];
    const channels = input.length;
    for (let i = 0; i < ch0.length; i++) {
      let s = ch0[i];
      if (channels > 1) {
        for (let c = 1; c < channels; c++) s += input[c][i];
        s /= channels;
      }
      this.acc += s;
      this.accN += 1;
      this.phase += 1;
      if (this.phase >= this.ratio) {
        this.phase -= this.ratio;
        this.push(this.acc / this.accN);
        this.acc = 0;
        this.accN = 0;
      }
    }
    return true;
  }
}

registerProcessor("kelvra-pcm-16k", KelvraPcm16kProcessor);
