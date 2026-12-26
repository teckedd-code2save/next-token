import type { Stage } from "./levels";

const ROOT: Record<Stage, number> = { tokenize: 0, embed: 5, attend: 3, transform: -2, sample: 7, loop: 0 };
const SCALE = [0, 3, 5, 7, 10, 12, 15, 17];
const PATTERN = [0, -1, 4, 2, -1, 3, 5, -1, 1, -1, 4, 6, -1, 3, 2, -1];

/** Everything is synthesized, so there are no audio files to load. */
export class Sound {
  muted = false;
  private ctx: AudioContext | null = null;
  private out: GainNode | null = null;
  private nextStep = 0;
  private step = 0;
  private streak = 0;
  private streakAt = 0;

  unlock() {
    if (!this.ctx) {
      try {
        this.ctx = new AudioContext();
      } catch {
        return;
      }
      this.out = this.ctx.createGain();
      this.out.gain.value = this.muted ? 0 : 0.5;
      const comp = this.ctx.createDynamicsCompressor();
      this.out.connect(comp).connect(this.ctx.destination);
    }
    if (this.ctx.state === "suspended") void this.ctx.resume();
  }

  setMuted(m: boolean) {
    this.muted = m;
    if (this.ctx && this.out) this.out.gain.setTargetAtTime(m ? 0 : 0.5, this.ctx.currentTime, 0.02);
  }

  private tone(freq: number, dur: number, type: OscillatorType, gain: number, at = 0, slide = 1) {
    if (!this.ctx || !this.out || this.muted) return;
    const t = this.ctx.currentTime + at;
    const o = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    o.type = type;
    o.frequency.setValueAtTime(freq, t);
    if (slide !== 1) o.frequency.exponentialRampToValueAtTime(freq * slide, t + dur);
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(gain, t + 0.006);
    g.gain.exponentialRampToValueAtTime(0.0008, t + dur);
    o.connect(g).connect(this.out);
    o.start(t);
    o.stop(t + dur + 0.02);
  }

  private noise(dur: number, gain: number, freq: number, at = 0) {
    if (!this.ctx || !this.out || this.muted) return;
    const t = this.ctx.currentTime + at;
    const buf = this.ctx.createBuffer(1, Math.ceil(this.ctx.sampleRate * dur), this.ctx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / d.length) ** 2;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    const f = this.ctx.createBiquadFilter();
    f.type = "bandpass";
    f.frequency.value = freq;
    const g = this.ctx.createGain();
    g.gain.value = gain;
    src.connect(f).connect(g).connect(this.out);
    src.start(t);
  }

  orb() {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    this.streak = now - this.streakAt < 0.6 ? Math.min(this.streak + 1, 15) : 0;
    this.streakAt = now;
    const n = SCALE[this.streak % 8] + 12 * Math.floor(this.streak / 8);
    this.tone(523 * 2 ** (n / 12), 0.12, "sine", 0.13);
  }
  positive() {
    this.tone(392, 0.14, "triangle", 0.25);
    this.tone(784, 0.18, "triangle", 0.18, 0.05);
  }
  correct() {
    [0, 4, 7, 12].forEach((n, i) => this.tone(392 * 2 ** (n / 12), 0.22, "triangle", 0.24, i * 0.05));
    this.noise(0.16, 0.35, 2400);
  }
  wrong() {
    this.tone(196, 0.4, "square", 0.12, 0, 0.6);
    this.noise(0.25, 0.4, 500);
  }
  hit() {
    this.tone(130, 0.35, "sawtooth", 0.2, 0, 0.4);
    this.noise(0.3, 0.8, 300);
  }
  jump() {
    this.tone(260, 0.16, "sine", 0.18, 0, 1.8);
  }
  duck() {
    this.tone(300, 0.14, "sine", 0.16, 0, 0.55);
  }
  lane() {
    this.noise(0.07, 0.22, 1500);
  }
  launch() {
    this.tone(180, 0.7, "triangle", 0.25, 0, 4);
  }
  clear() {
    [0, 4, 7, 12, 16, 19, 24].forEach((n, i) => this.tone(294 * 2 ** (n / 12), 0.5, "triangle", 0.2, i * 0.09));
  }
  over() {
    [7, 3, 0, -5].forEach((n, i) => this.tone(262 * 2 ** (n / 12), 0.5, "triangle", 0.22, i * 0.17));
  }

  /** Call each frame while playing. Schedules the backing pattern slightly ahead. */
  music(stage: Stage, speed: number) {
    if (!this.ctx || !this.out || this.muted) return;
    const now = this.ctx.currentTime;
    if (this.nextStep < now - 0.3) this.nextStep = now + 0.05;
    const len = 60 / (92 + speed * 2.2) / 4;
    while (this.nextStep < now + 0.12) {
      const at = this.nextStep - now;
      const i = this.step % 16;
      const root = 110 * 2 ** (ROOT[stage] / 12);
      const p = PATTERN[(i + (this.step >> 5) * 3) % 16];
      if (p >= 0) this.tone(root * 2 * 2 ** (SCALE[p] / 12), 0.16, "triangle", 0.06, at);
      if (i % 4 === 0) this.tone(root / 2, 0.22, "sine", 0.3, at, 0.8);
      if (i === 6 || i === 14) this.tone(root * 0.75, 0.16, "sine", 0.22, at);
      if (i % 4 === 2) this.noise(0.03, 0.1, 7000, at);
      this.step++;
      this.nextStep += len;
    }
  }
}
