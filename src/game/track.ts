import { getLevel, show, type Difficulty, type Level, type Stage } from "./levels";

export const LANE = 3.3;
export const laneX = (lane: number) => (lane - 1) * LANE;

export type Move = "jump" | "duck";

export interface Orb {
  s: number;
  x: number;
  y: number;
  taken: boolean;
}

export interface Obstacle {
  kind: "wall" | "low" | "high";
  s: number;
  lane: number;
  /** Lane the wall slides out of, if it moves. */
  from?: number;
  label: string;
  done: boolean;
}

export interface Pickup {
  kind: "positive" | "norm" | "skip" | "cache";
  s: number;
  lane: number;
  label: string;
  /** Length of the skip-connection flight. */
  flight?: number;
  done: boolean;
}

export interface GateOption {
  label: string;
  /** Attention weight or sampling probability, 0..1. */
  weight: number;
  /** Raw token (with any leading space), for live sample gates: this is what
   *  the player picked and what gets fed back into the model. */
  token?: string;
}

export interface Gate {
  kind: "tokenize" | "attend" | "sample";
  s: number;
  options: GateOption[];
  correct: number;
  ask: string;
  /** Prompt token index, or output index for sampling. */
  index: number;
  picked: number | null;
}

export interface Section {
  stage: Stage;
  start: number;
  end: number;
  pass: number;
  title: string;
  /** Orbs in an embedding section, for the fill meter. */
  dims?: number;
  final?: boolean;
}

/** What a perfect player does at each row. Drives the title-screen autopilot. */
export interface Solution {
  s: number;
  lane: number;
  move?: Move;
}

export interface Track {
  level: Level;
  diff: Difficulty;
  sections: Section[];
  gates: Gate[];
  obstacles: Obstacle[];
  pickups: Pickup[];
  orbs: Orb[];
  solutions: Solution[];
  finish: number;
}

export function makeRng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const LABELS: Record<Stage, string[]> = {
  tokenize: ["�", "???", "0xFF"],
  embed: ["[pad]", "[pad]", "NaN"],
  attend: ["−∞"],
  transform: ["−0.7", "−1.2", "−0.3", "−2.1", "−0.9"],
  sample: ["top-k"],
  loop: [""],
};

/** Decoys are never a valid continuation of the remaining text, so exactly one gate is right. */
export function tokenDecoys(level: Level, index: number, tricky: number, rng: () => number): [string, string] {
  const target = show(level.tokens[index]);
  const rest = level.tokens.slice(index).join("").trim().replace(/^, /, "").toLowerCase();
  const ok = (c: string) => c.length > 0 && !rest.startsWith(c.toLowerCase());
  const out: string[] = [];
  const add = (c: string) => {
    if (out.length < 2 && ok(c) && !out.some((o) => o.toLowerCase() === c.toLowerCase())) out.push(c);
  };

  const misspelled: string[] = [];
  if (target.length >= 3) {
    const i = 1 + Math.floor(rng() * (target.length - 2));
    misspelled.push(target.slice(0, i) + target[i + 1] + target[i] + target.slice(i + 2));
    misspelled.push(target.slice(1));
  }
  const vowels = "aeiou";
  const v = [...target].findIndex((c) => vowels.includes(c));
  if (v >= 0) {
    const swap = vowels[(vowels.indexOf(target[v]) + 1 + Math.floor(rng() * 4)) % 5];
    misspelled.push(target.slice(0, v) + swap + target.slice(v + 1));
  }
  misspelled.sort(() => rng() - 0.5);

  const pool = [...level.tokens, ...level.output.map((o) => o.text)].map(show).filter((t) => t !== target);
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  if (rng() < tricky && misspelled[0]) add(misspelled[0]);
  if (rng() < tricky * 0.7 && misspelled[1]) add(misspelled[1]);
  pool.forEach(add);
  misspelled.forEach(add);
  ["the", "xyz", "qu"].forEach(add);
  return [out[0], out[1]];
}

export function buildTrack(levelIndex: number, seed: number): Track {
  const { level, diff } = getLevel(levelIndex);
  const rng = makeRng(seed);
  const v = diff.speed;
  const track: Track = {
    level,
    diff,
    sections: [],
    gates: [],
    obstacles: [],
    pickups: [],
    orbs: [],
    solutions: [],
    finish: 0,
  };
  let s = v * 0.4;
  let lastLane = 1;
  let lastWasMove = false;

  const pick = <T,>(arr: T[]) => arr[Math.floor(rng() * arr.length)];
  const orb = (at: number, x: number, y = 1) => track.orbs.push({ s: at, x, y, taken: false });
  const obstacle = (kind: Obstacle["kind"], at: number, lane: number, stage: Stage, from?: number) =>
    track.obstacles.push({ kind, s: at, lane, from, label: pick(LABELS[stage]), done: false });

  const section = (stage: Stage, title: string, pass: number, body: (start: number) => number, extra?: Partial<Section>) => {
    const start = s;
    const end = body(start);
    track.sections.push({ stage, title, pass, start, end, ...extra });
    s = end;
  };

  const gate = (kind: Gate["kind"], at: number, answer: GateOption, others: GateOption[], ask: string, index: number) => {
    const correct = Math.floor(rng() * 3);
    const rest = rng() < 0.5 ? [others[0], others[1]] : [others[1], others[0]];
    const options = [0, 1, 2].map((l) => (l === correct ? answer : rest.shift()!));
    track.gates.push({ kind, s: at, options, correct, ask, index, picked: null });
    track.solutions.push({ s: at, lane: correct });
    lastLane = correct;
    lastWasMove = false;
  };

  /** One row of obstacles. There is always a way through, and orbs mark it. */
  const row = (at: number, stage: Stage, orbs = true) => {
    const roll = rng();
    const hard = Math.min(1, levelIndex / 5);
    let lane = lastLane;
    let move: Move | undefined;
    if (!lastWasMove && roll < 0.2) {
      move = "jump";
      for (let l = 0; l < 3; l++) obstacle("low", at, l, stage);
    } else if (!lastWasMove && roll < 0.38) {
      move = "duck";
      for (let l = 0; l < 3; l++) obstacle("high", at, l, stage);
    } else if (rng() < diff.movers) {
      // The open lane closes as the wall slides across, and a new one opens.
      lane = 1;
      const edge = rng() < 0.5 ? 0 : 2;
      obstacle("wall", at, edge, stage);
      obstacle("wall", at, 2 - edge, stage, 1);
    } else if (!lastWasMove && rng() < 0.3 * hard) {
      lane = Math.floor(rng() * 3);
      move = "jump";
      for (let l = 0; l < 3; l++) obstacle(l === lane ? "low" : "wall", at, l, stage);
    } else if (rng() < 0.35 + 0.4 * hard) {
      lane = (lastLane + 1 + Math.floor(rng() * 2)) % 3;
      for (let l = 0; l < 3; l++) if (l !== lane) obstacle("wall", at, l, stage);
    } else {
      obstacle("wall", at, lastLane, stage);
      lane = lastLane === 1 ? (rng() < 0.5 ? 0 : 2) : 1;
    }
    if (orbs) {
      for (let i = -1; i <= 1; i++) {
        const y = move === "jump" ? 2.6 - Math.abs(i) * 0.5 : move === "duck" ? 0.7 : 1;
        orb(at + i * 2.2, laneX(lane), y);
      }
    }
    track.solutions.push({ s: at, lane, move });
    lastLane = lane;
    lastWasMove = !!move;
  };

  const embed = (pass: number, seconds: number) => {
    const before = track.orbs.length;
    section("embed", "Embed", pass, (start) => {
      const len = seconds * v;
      const wave = Math.max(34, v * 2.5);
      const phase = rng() < 0.5 ? 0 : Math.PI;
      const x = (at: number) => Math.sin(((at - start) / wave) * Math.PI * 2 + phase) * LANE;
      const from = start + v * 0.7;
      const to = start + len - v * 0.4;
      for (let at = from; at < to; at += 3) orb(at, x(at));
      let k = 0;
      for (let at = from + v * 0.5; at < to; at += Math.max(v * 0.62, 9)) {
        const near = Math.round(x(at) / LANE) + 1;
        track.solutions.push({ s: at, lane: near });
        lastLane = near;
        // Padding blocks sit on the far side of the wave.
        if (levelIndex > 0 && near !== 1 && k++ % 2 === 0) obstacle("wall", at, 2 - near, "embed");
      }
      lastWasMove = false;
      return start + len;
    });
    track.sections[track.sections.length - 1].dims = track.orbs.length - before;
  };

  const attend = (pass: number, layer: number) => {
    const q = level.attention[pass]?.[layer];
    if (!q) return;
    section("attend", "Attend", pass, (start) => {
      const at = start + v * diff.read;
      row(start + v * diff.read * 0.36, "attend");
      const hint = diff.hint;
      const mix = (w: number) => w * hint + (1 - hint) * 0.33;
      gate(
        "attend",
        at,
        { label: q.key, weight: mix(0.84) },
        [
          { label: q.others[0], weight: mix(0.1) },
          { label: q.others[1], weight: mix(0.06) },
        ],
        q.ask,
        0,
      );
      return at + v * 0.7;
    });
  };

  const transform = (pass: number, rows: number) => {
    section("transform", "Transform", pass, (start) => {
      const gap = v * diff.row;
      let at = start + v * 1.0;
      const skipAt = rows >= 5 ? 1 + Math.floor(rng() * (rows - 4)) : -1;
      const normAt = rows - 1;
      for (let i = 0; i < rows; i++) {
        row(at, "transform", i < skipAt || i >= skipAt + 3 || skipAt < 0);
        const here = lastLane;
        if (i === skipAt - 1) {
          // Skip connection: launches the player over the next three rows.
          const from = at + gap * 0.5;
          const flight = gap * 3;
          track.pickups.push({ kind: "skip", s: from, lane: here, label: "SKIP", flight, done: false });
          for (let k = 2; k < 13; k++) {
            const u = k / 14;
            orb(from + flight * u, laneX(here), 1 + 6.6 * 4 * u * (1 - u));
          }
        } else if (i === normAt - 1) {
          track.pickups.push({ kind: "norm", s: at + gap * 0.5, lane: here, label: "NORM", done: false });
        } else if (rng() < 0.7) {
          const label = `+${(0.2 + rng() * 2.4).toFixed(1)}`;
          track.pickups.push({ kind: "positive", s: at + gap * 0.5, lane: here, label, done: false });
        }
        at += gap;
      }
      return at;
    });
  };

  const sample = (pass: number) => {
    const out = level.output[pass];
    section("sample", "Sample", pass, (start) => {
      const at = start + v * (diff.read * 0.95);
      if (rng() < diff.clutter * 0.7) row(start + v * diff.read * 0.3, "sample");
      const rem = 1 - diff.topP;
      gate(
        "sample",
        at,
        { label: show(out.text), weight: diff.topP },
        [
          { label: show(out.others[0]), weight: rem * 0.6 },
          { label: show(out.others[1]), weight: rem * 0.4 },
        ],
        "Pick the most likely token",
        pass,
      );
      return at + v * 0.5;
    });
  };

  const loop = (pass: number) =>
    section("loop", "Append", pass, (start) => {
      const len = v * 2.3;
      for (let at = start + 5; at < start + len - 5; at += 3) orb(at, laneX(lastLane));
      return start + len;
    });

  // Prefill: the whole prompt goes through at once.
  section("tokenize", "Tokenize", 0, (start) => {
    let at = start + v * 2.4;
    level.tokens.forEach((t, i) => {
      const decoys = tokenDecoys(level, i, diff.trickyTokens, rng);
      gate(
        "tokenize",
        at,
        { label: show(t), weight: 1 },
        decoys.map((d) => ({ label: d, weight: 1 })),
        "Which piece comes next?",
        i,
      );
      const between = at + v * diff.gate * 0.45;
      if (i < level.tokens.length - 1) {
        if (rng() < diff.clutter) row(between, "tokenize", false);
        else for (let k = 0; k < 3; k++) orb(between + k * 2.2, laneX(lastLane));
      }
      at += v * diff.gate;
    });
    return at - v * diff.gate + v * 0.8;
  });
  embed(0, 5);
  const half = Math.ceil(diff.rows * 0.6);
  attend(0, 0);
  transform(0, half);
  attend(0, 1);
  transform(0, half);
  sample(0);

  // Decode: one pass per new token.
  for (let p = 1; p < level.output.length; p++) {
    loop(p);
    embed(p, 3);
    attend(p, 0);
    transform(p, diff.rows);
    sample(p);
  }

  track.finish = s + v * 2;
  section("loop", "Append", level.output.length, (start) => start + 3000, { final: true });
  return track;
}
