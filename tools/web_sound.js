// The browser's sound thread: plays what the program put in its ring
// (engine/src/platform/speaker.rs, `Ring`).

const STATE = 0, READ = 1, WRITE = 2, MISSED = 3, HEAD = 4, OVER = 3;

registerProcessor('engine-sound', class extends AudioWorkletProcessor {
  constructor({ processorOptions: { memory, ring, frames } }) {
    super();
    this.head = new Int32Array(memory, ring, HEAD);
    this.samples = new Float32Array(memory, ring + HEAD * 4, frames * 2);
    this.last = frames - 1;
  }

  process(_, [[left, right]]) {
    const { head, samples, last } = this;
    const read = Atomics.load(head, READ);
    const n = Math.min(Atomics.load(head, WRITE) - read | 0, left.length);
    for (let i = 0; i < n; i++) {
      const at = (read + i & last) * 2;
      left[i] = samples[at];
      right[i] = samples[at + 1];
    }
    Atomics.store(head, READ, read + n | 0);
    if (n < left.length) Atomics.add(head, MISSED, left.length - n);
    return Atomics.load(head, STATE) !== OVER;
  }
});
