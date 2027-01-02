/**
 * Build helpers for Live Inference mode.
 *
 * Unlike classic levels, the next sample token is not known ahead of time —
 * it depends on which candidate the player picks. The engine starts with a
 * prefill track for the seed prompt plus one decode pass built from an
 * initial set of candidates, and after each sample gate calls `appendPass`
 * to add the next decode pass using candidates predicted by the in-browser
 * model from the context including the player's actual pick.
 *
 * Everything runs locally: there is no server endpoint and no API key.
 */
import type { Difficulty } from "./levels";
import { show, type Stage } from "./levels";
import { model, tokenize as lmTokenize, type Candidate } from "./livemodel";
import { makeRng, type GateOption, type Obstacle, type Orb, type Section, type Track, LANE, laneX } from "./track";

export type { Candidate };

const LABELS: Record<Stage, string[]> = {
  tokenize: ["?", "??", "???"],
  embed: ["·", "·", "·"],
  attend: [],
  transform: ["−", "−", "+", "−", "+"],
  sample: [],
  loop: [""],
};

export interface PassCtx {
  v: number;
  rng: () => number;
  diff: Difficulty;
  lastLane: number;
  lastWasMove: boolean;
  contextPieces: string[];
  /** Shortens each decode pass on long stages so more tokens stay playable. */
  embedScale: number;
  appendScale: number;
  /** Inference vs training vs quantization theming for titles/asks. */
  theme: "inference" | "training" | "quantize";
  /** Tokens in the starting prompt (pass indices are offset by this). */
  seedCount: number;
  /** Training only: fixed target continuation the model is trained toward. */
  targets?: string[];
  /** Quantize only: weight chunks to compress, one per pass. */
  qWeights?: number[][];
}

function pick<T>(arr: T[], rng: () => number) {
  return arr[Math.floor(rng() * arr.length)];
}

function labelFor(stage: Stage, rng: () => number) {
  const l = LABELS[stage];
  return l.length ? pick(l, rng) : "";
}

function row(ctx: PassCtx, track: Track, at: number, stage: Stage, emitOrbs: boolean) {
  const { rng, diff } = ctx;
  const roll = rng();
  let lane = ctx.lastLane;
  let move: "jump" | "duck" | undefined;
  const obs: Obstacle[] = [];
  const orbs: Orb[] = [];
  if (!ctx.lastWasMove && roll < 0.18) {
    move = "jump";
    for (let l = 0; l < 3; l++) obs.push({ kind: "low", s: at, lane: l, label: labelFor(stage, rng), done: false });
  } else if (!ctx.lastWasMove && roll < 0.34) {
    move = "duck";
    for (let l = 0; l < 3; l++) obs.push({ kind: "high", s: at, lane: l, label: labelFor(stage, rng), done: false });
  } else if (rng() < diff.movers) {
    lane = 1;
    const edge = rng() < 0.5 ? 0 : 2;
    obs.push({ kind: "wall", s: at, lane: edge, label: labelFor(stage, rng), done: false });
    obs.push({ kind: "wall", s: at, lane: 2 - edge, label: labelFor(stage, rng), done: false, from: 1 });
  } else if (rng() < 0.6) {
    lane = (ctx.lastLane + 1 + Math.floor(rng() * 2)) % 3;
    for (let l = 0; l < 3; l++) if (l !== lane) obs.push({ kind: "wall", s: at, lane: l, label: labelFor(stage, rng), done: false });
  } else {
    obs.push({ kind: "wall", s: at, lane: ctx.lastLane, label: labelFor(stage, rng), done: false });
    lane = ctx.lastLane === 1 ? (rng() < 0.5 ? 0 : 2) : 1;
  }
  if (emitOrbs) {
    for (let i = -1; i <= 1; i++) {
      const y = move === "jump" ? 2.6 - Math.abs(i) * 0.5 : move === "duck" ? 0.7 : 1;
      orbs.push({ s: at + i * 2.2, x: laneX(lane), y, taken: false });
    }
  }
  track.obstacles.push(...obs);
  track.orbs.push(...orbs);
  track.solutions.push({ s: at, lane, move });
  ctx.lastLane = lane;
  ctx.lastWasMove = !!move;
}

function pushSection(track: Track, s: Section) {
  track.sections.push(s);
}

function recentKey(ctx: PassCtx): { key: string; others: [string, string] } {
  const nonWs = ctx.contextPieces.filter((t) => !/^\s*$/.test(t)).map(show);
  const key = nonWs[nonWs.length - 1] ?? "token";
  const used = new Set<string>([key]);
  const others: string[] = [];
  for (let i = nonWs.length - 2; i >= 0 && others.length < 2; i--) {
    if (!used.has(nonWs[i])) {
      others.push(nonWs[i]);
      used.add(nonWs[i]);
    }
  }
  while (others.length < 2) {
    const w = pick(["the", "a", "it", "on", "to", "and"], ctx.rng);
    if (!used.has(w)) {
      others.push(w);
      used.add(w);
    }
  }
  return { key, others: [others[0], others[1]] };
}

function addSampleGate(track: Track, ctx: PassCtx, secStart: number, pass: number, preds: Candidate[], ask = "Pick the most likely token", targetToken?: string): { s: number; correct: number } {
  const { v, diff, rng } = ctx;
  const at = secStart + v * (diff.read * 0.8);
  if (rng() < diff.clutter * 0.5) row(ctx, track, secStart + v * diff.read * 0.3, "sample", true);
  while (preds.length < 3) preds.push({ token: ".", p: 0.05 });
  // Training: the correct lane is the fixed target token (teacher forcing
  // feeds it back in after the gate); the model's guesses are distractors.
  if (targetToken) {
    const distractors = preds.filter((p) => p.token !== targetToken).slice(0, 2);
    while (distractors.length < 2) distractors.push({ token: ".", p: 0.05 });
    const targetP = preds.find((p) => p.token === targetToken)?.p ?? 0.05;
    const opts: GateOption[] = [
      { label: show(targetToken), weight: targetP, token: targetToken },
      { label: show(distractors[0].token), weight: distractors[0].p, token: distractors[0].token },
      { label: show(distractors[1].token), weight: distractors[1].p, token: distractors[1].token },
    ];
    for (let i = opts.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [opts[i], opts[j]] = [opts[j], opts[i]];
    }
    const correct = opts.findIndex((o) => o.token === targetToken);
    track.gates.push({ kind: "sample", s: at, options: opts, correct, ask, index: pass, picked: null });
    track.solutions.push({ s: at, lane: correct });
    ctx.lastLane = correct;
    ctx.lastWasMove = false;
    track.level.output.push(targetToken as never);
    return { s: at, correct };
  }
  const order = [0, 1, 2];
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  const options: GateOption[] = [];
  let correct = 0;
  for (let l = 0; l < 3; l++) {
    const src = order[l];
    options.push({ label: show(preds[src].token), weight: preds[src].p, token: preds[src].token });
    if (src === 0) correct = l;
  }
  track.gates.push({ kind: "sample", s: at, options, correct, ask, index: pass, picked: null });
  track.solutions.push({ s: at, lane: correct });
  ctx.lastLane = correct;
  ctx.lastWasMove = false;
  track.level.output.push(preds[0].token as never);
  return { s: at, correct };
}

export interface LiveLevel {
  name: string;
  /** How many tokens the player must write to clear the level. */
  passes: number;
  diff: Difficulty;
  /** Shown on the clear screen — a different idea at every stage. */
  lesson: string;
}

/**
 * Live stages. Each one is longer, faster and more crowded than the last:
 * token count rises from 4 to 8 while speed, obstacle density and moving
 * walls climb and the probability hints fade out.
 */
export const LIVE_LEVELS: LiveLevel[] = [
  {
    name: "First words", passes: 6,
    diff: { speed: 15, gate: 2.3, read: 3.6, row: 1.25, rows: 5, clutter: 0, topP: 0.74, temperature: 0, hint: 1, trickyTokens: 0, movers: 0 },
    lesson: "",
  },
  {
    name: "Longer sentences", passes: 8,
    diff: { speed: 17, gate: 2.1, read: 3.4, row: 1.15, rows: 6, clutter: 0.25, topP: 0.68, temperature: 0.1, hint: 0.8, trickyTokens: 0.25, movers: 0.05 },
    lesson: "",
  },
  {
    name: "Quick steps", passes: 10,
    diff: { speed: 18.5, gate: 2, read: 3.2, row: 1.05, rows: 7, clutter: 0.45, topP: 0.6, temperature: 0.25, hint: 0.5, trickyTokens: 0.4, movers: 0.12 },
    lesson: "",
  },
  {
    name: "Crowded track", passes: 11,
    diff: { speed: 20.5, gate: 1.9, read: 3, row: 0.98, rows: 8, clutter: 0.55, topP: 0.55, temperature: 0.4, hint: 0.3, trickyTokens: 0.55, movers: 0.18 },
    lesson: "",
  },
  {
    name: "Full speed", passes: 13,
    diff: { speed: 22, gate: 1.8, read: 2.85, row: 0.9, rows: 9, clutter: 0.65, topP: 0.5, temperature: 0.55, hint: 0.15, trickyTokens: 0.7, movers: 0.24 },
    lesson: "",
  },
  {
    name: "Long haul", passes: 14,
    diff: { speed: 23.5, gate: 1.7, read: 2.7, row: 0.84, rows: 10, clutter: 0.75, topP: 0.46, temperature: 0.7, hint: 0, trickyTokens: 0.85, movers: 0.3 },
    lesson: "",
  },
  {
    name: "No brakes", passes: 16,
    diff: { speed: 25, gate: 1.6, read: 2.55, row: 0.78, rows: 11, clutter: 0.85, topP: 0.42, temperature: 0.85, hint: 0, trickyTokens: 1, movers: 0.36 },
    lesson: "",
  },
];

/** After the seven written stages, the last one repeats at rising speed. */
export function getLiveLevel(index: number): LiveLevel {
  if (index < LIVE_LEVELS.length) return LIVE_LEVELS[index];
  const extra = index - LIVE_LEVELS.length + 1;
  const last = LIVE_LEVELS[LIVE_LEVELS.length - 1];
  return {
    name: last.name,
    passes: last.passes,
    lesson: last.lesson,
    diff: {
      ...last.diff,
      speed: Math.min(33, last.diff.speed + extra * 1.1),
      row: Math.max(0.66, last.diff.row - extra * 0.015),
      gate: Math.max(1.3, last.diff.gate - extra * 0.04),
      read: Math.max(2.1, last.diff.read - extra * 0.05),
      movers: Math.min(0.6, last.diff.movers + extra * 0.03),
    },
  };
}

/**
 * The three candidates shown at a Sample gate for a context that already
 * includes the player's latest pick.
 *
 * The top candidate is always the model's most likely token. The other two
 * are sampled (weighted by their probabilities) from ranks 2–6 instead of
 * always being ranks 2 and 3 — the way temperature sampling picks plausible
 * alternatives rather than the same near-duplicates every time. That, plus
 * the model's repetition penalty, is what stops runs collapsing into the
 * same few canned lines.
 *
 * Synchronous and entirely in-browser: no network wait, ever.
 */
export type LiveStrategy = "greedy" | "balanced" | "wild";

/** Training stages: same runner, different loop — dataset in, loss down. */
export const TRAINING_LEVELS: LiveLevel[] = [
  {
    name: "First epoch", passes: 6,
    diff: { speed: 15, gate: 2.3, read: 3.6, row: 1.25, rows: 5, clutter: 0, topP: 0.74, temperature: 0, hint: 1, trickyTokens: 0, movers: 0 },
    lesson: "",
  },
  {
    name: "Lower loss", passes: 8,
    diff: { speed: 18, gate: 2.1, read: 3.4, row: 1.15, rows: 6, clutter: 0.25, topP: 0.68, temperature: 0.1, hint: 0.5, trickyTokens: 0.25, movers: 0.05 },
    lesson: "",
  },
  {
    name: "Generalise", passes: 10,
    diff: { speed: 21, gate: 2.0, read: 3.2, row: 1.1, rows: 7, clutter: 0.4, topP: 0.62, temperature: 0.2, hint: 0.25, trickyTokens: 0.35, movers: 0.1 },
    lesson: "",
  },
];

export function getTrainingLevel(index: number): LiveLevel {
  if (index < TRAINING_LEVELS.length) return TRAINING_LEVELS[index];
  const last = TRAINING_LEVELS[TRAINING_LEVELS.length - 1];
  return { ...last, diff: { ...last.diff, speed: Math.min(33, last.diff.speed + (index - 2) * 0.7) } };
}

/** Quantization stages: shrink a trained model, check the output survives. */
export const QUANTIZE_LEVELS: LiveLevel[] = [
  {
    name: "32 to 8 bit", passes: 6,
    diff: { speed: 15, gate: 2.3, read: 3.6, row: 1.25, rows: 5, clutter: 0, topP: 0.74, temperature: 0, hint: 1, trickyTokens: 0, movers: 0 },
    lesson: "",
  },
  {
    name: "8 to 4 bit", passes: 8,
    diff: { speed: 18, gate: 2.1, read: 3.4, row: 1.15, rows: 6, clutter: 0.25, topP: 0.68, temperature: 0.1, hint: 0.5, trickyTokens: 0.25, movers: 0.05 },
    lesson: "",
  },
  {
    name: "Ship small", passes: 10,
    diff: { speed: 21, gate: 2.0, read: 3.2, row: 1.1, rows: 7, clutter: 0.4, topP: 0.62, temperature: 0.2, hint: 0.25, trickyTokens: 0.35, movers: 0.1 },
    lesson: "",
  },
];

export function getQuantizeLevel(index: number): LiveLevel {
  if (index < QUANTIZE_LEVELS.length) return QUANTIZE_LEVELS[index];
  const last = QUANTIZE_LEVELS[QUANTIZE_LEVELS.length - 1];
  return { ...last, diff: { ...last.diff, speed: Math.min(33, last.diff.speed + (index - 2) * 0.7) } };
}

/** The fixed sentence a training run teaches: greedy continuation of the
 *  seed prompt, computed once so every epoch targets the same tokens. */
function greedyRollout(startingContext: string[], n: number): string[] {
  const out: string[] = [];
  const ctx = [...startingContext];
  for (let i = 0; i < n; i++) {
    const ranked = model().predict(lmTokenize(ctx.join("")), 20);
    const tok = ranked[0]?.token ?? ".";
    out.push(tok);
    ctx.push(tok);
  }
  return out;
}

export function nextCandidates(tokens: string[], rand: () => number = Math.random, strategy: LiveStrategy = "balanced"): Candidate[] {
  const ranked = model().predict(lmTokenize(tokens.join("")), 20);
  if (ranked.length <= 3) return ranked;
  if (strategy === "greedy") {
    const shown = ranked.slice(0, 3);
    const sum = shown.reduce((s, c) => s + c.p, 0) || 1;
    return shown.map((c) => ({ token: c.token, p: c.p / sum }));
  }
  // Balanced: top token plus two sampled from ranks 2-6, as before.
  // Wild: wider pool (ranks 2-12) with flattened probabilities (temperature).
  const pool = [...ranked.slice(1, strategy === "wild" ? 12 : 6)];
  const weightOf = (p: number) => (strategy === "wild" ? Math.sqrt(Math.max(p, 0)) : p);
  const shown: Candidate[] = [ranked[0]];
  while (shown.length < 3 && pool.length) {
    const total = pool.reduce((s, c) => s + weightOf(c.p), 0) || 1;
    let r = rand() * total;
    let idx = 0;
    while (idx < pool.length - 1 && r > weightOf(pool[idx].p)) {
      r -= weightOf(pool[idx].p);
      idx++;
    }
    shown.push(pool.splice(idx, 1)[0]);
  }
  shown.sort((x, y) => y.p - x.p);
  const sum = shown.reduce((s, c) => s + weightOf(c.p), 0) || 1;
  return shown.map((c) => ({ token: c.token, p: weightOf(c.p) / sum }));
}

/** First-pass candidates for a seed prompt; same in-browser prediction. */
export function initialPredict(tokens: string[], strategy: LiveStrategy = "balanced"): Candidate[] {
  return nextCandidates(tokens, Math.random, strategy);
}

export function makeLiveTrack(seed: number, startingContext: string[], initialCandidates: Candidate[], maxPasses: number, levelIndex = 0, theme: "inference" | "training" | "quantize" = "inference"): Track & { _ctx: PassCtx; _maxPasses: number } {
  const baseDiff: Difficulty = theme === "training" ? getTrainingLevel(levelIndex).diff : theme === "quantize" ? getQuantizeLevel(levelIndex).diff : getLiveLevel(levelIndex).diff;
  // Longer stages write more tokens; compress each pass a little so a
  // 16-token stage is a few minutes, not ten. Reading time (diff.read) is
  // only trimmed gently — gates still need time to be read.
  const passScale = maxPasses >= 14 ? 0.62 : maxPasses >= 11 ? 0.74 : maxPasses >= 9 ? 0.86 : 1;
  const liveDiff: Difficulty = {
    ...baseDiff,
    read: baseDiff.read * (maxPasses >= 14 ? 0.85 : maxPasses >= 11 ? 0.92 : 1),
    rows: Math.max(5, baseDiff.rows - (maxPasses >= 14 ? 2 : maxPasses >= 11 ? 1 : 0)),
  };
  const v = liveDiff.speed;
  const rng = makeRng(seed);
  const track: Track = {
    level: {
      name: theme === "training" ? `Training ${levelIndex + 1}: ${getTrainingLevel(levelIndex).name}` : theme === "quantize" ? `Quantize ${levelIndex + 1}: ${getQuantizeLevel(levelIndex).name}` : `Live level ${levelIndex + 1}: ${getLiveLevel(levelIndex).name}`,
      tokens: startingContext,
      attention: [],
      output: [],
      lesson: "",
    },
    diff: liveDiff,
    sections: [],
    gates: [],
    obstacles: [],
    pickups: [],
    orbs: [],
    solutions: [],
    finish: 0,
  };
  const targets = theme === "training" ? greedyRollout(startingContext, maxPasses) : undefined;
  const qWeights =
    theme === "quantize"
      ? Array.from({ length: maxPasses }, () => Array.from({ length: 4 }, () => Math.round((rng() * 3.6 - 1.8) * 100) / 100))
      : undefined;
  const ctx: PassCtx = { v, rng, diff: liveDiff, lastLane: 1, lastWasMove: false, contextPieces: [...startingContext], embedScale: passScale, appendScale: passScale, theme, seedCount: startingContext.length, targets, qWeights };

  let s = v * 0.4;
  // Prefill tokenize for the starting prompt.
  {
    const start = s;
    let at = start + v * 2.0;
    for (let i = 0; i < startingContext.length; i++) {
      const text = startingContext[i];
      const decos = decoysFor(text, ctx);
      const correct = Math.floor(rng() * 3);
      const options: GateOption[] = [0, 1, 2].map((l) => (l === correct ? { label: show(text), weight: 1 } : { label: decos.shift()!, weight: 1 }));
      track.gates.push({ kind: "tokenize", s: at, options, correct, ask: "Which piece comes next?", index: i, picked: null });
      track.solutions.push({ s: at, lane: correct });
      ctx.lastLane = correct;
      ctx.lastWasMove = false;
      if (i < startingContext.length - 1) row(ctx, track, at + v * liveDiff.gate * 0.45, "tokenize", false);
      at += v * liveDiff.gate;
    }
    const end = at - v * liveDiff.gate + v * 0.8;
    pushSection(track, { stage: "tokenize", title: theme === "quantize" ? "Weights" : "Tokenize", pass: 0, start, end });
    s = end;
  }

  buildDecodePass(track, ctx, s, startingContext.length, initialCandidates);
  track.finish = track.sections[track.sections.length - 1].end + v * 2;
  pushSection(track, { stage: "loop", title: theme === "training" ? "Update" : theme === "quantize" ? "Ship" : "Append", pass: ctx.contextPieces.length, start: track.finish - v, end: track.finish + 3000, final: true });
  return Object.assign(track, { _ctx: ctx, _maxPasses: maxPasses });
}

/** Training-path track: the same runner loop, themed as data → forward →
 *  loss → backward → update instead of inference. */
export function makeTrainingTrack(seed: number, startingContext: string[], initialCandidates: Candidate[], maxPasses: number, levelIndex = 0): Track & { _ctx: PassCtx; _maxPasses: number } {
  return makeLiveTrack(seed, startingContext, initialCandidates, maxPasses, levelIndex, "training");
}

/**
 * Round a chunk of weights onto an integer grid (block quantization with a
 * per-chunk scale). `clip` simulates botching the clipping range: outliers
 * are clamped to 80% of the range first, which raises the error.
 */
export function quantizeChunk(weights: number[], bits: number, clip: boolean): { scale: number; out: number[]; err: number } {
  const limit = Math.max(0.01, ...weights.map((w) => Math.abs(w)));
  const cap = clip ? limit * 0.8 : limit;
  const steps = Math.max(1, 2 ** (bits - 1) - 1);
  const scale = cap / steps || 1;
  const out = weights.map((w) => {
    const c = Math.max(-cap, Math.min(cap, w));
    return Math.round(c / scale) * scale;
  });
  const err = weights.reduce((s, w, i) => s + Math.abs(out[i] - w), 0) / Math.max(1, weights.length);
  return { scale, out, err };
}

/** Quantization-path track: same runner, compressing weights instead of learning. */
export function makeQuantizeTrack(seed: number, startingContext: string[], initialCandidates: Candidate[], maxPasses: number, levelIndex = 0): Track & { _ctx: PassCtx; _maxPasses: number } {
  return makeLiveTrack(seed, startingContext, initialCandidates, maxPasses, levelIndex, "quantize");
}

/**
 * Call after resolving a sample gate; appends another decode pass using the
 * provided candidates and extends `track.finish`.
 */
export function appendPass(track: Track, chosenToken: string, nextCandidates: Candidate[]) {
  const ctx = (track as Track & { _ctx: PassCtx })._ctx;
  ctx.contextPieces.push(chosenToken);
  const lastIdx = track.sections.findIndex((s) => s.final);
  if (lastIdx >= 0) track.sections.splice(lastIdx, 1);
  const startAt = track.sections[track.sections.length - 1].end;
  buildDecodePass(track, ctx, startAt, ctx.contextPieces.length, nextCandidates);
  track.finish = track.sections[track.sections.length - 1].end + ctx.v * 2;
  pushSection(track, { stage: "loop", title: ctx.theme === "training" ? "Update" : ctx.theme === "quantize" ? "Ship" : "Append", pass: ctx.contextPieces.length, start: track.finish - ctx.v, end: track.finish + 3000, final: true });
}

function decoysFor(target: string, ctx: PassCtx): string[] {
  const raw = show(target);
  const out: string[] = [];
  const add = (w: string) => {
    if (out.length < 2 && w && w !== raw && !out.includes(w)) out.push(w);
  };
  if (raw.length >= 3) {
    const i = 1 + Math.floor(ctx.rng() * (raw.length - 2));
    add(raw.slice(0, i) + raw[i + 1] + raw[i] + raw.slice(i + 2));
  }
  const pool = ["the", "and", "it", "on", "is", "to", "a", "of", "warm", "sat", "next", "mat", "out", "for", "part", "one", "run", "she", "he", "but", "not"];
  for (let i = 0; i < 20 && out.length < 2; i++) add(pick(pool, ctx.rng));
  return out;
}

function buildDecodePass(track: Track, ctx: PassCtx, start: number, pass: number, preds: Candidate[]) {
  const { v, diff, rng } = ctx;
  let s = start;
  const addSec = (stage: Stage, title: string, body: (secStart: number) => number, extra?: Partial<Section>) => {
    const secStart = s;
    const end = body(secStart);
    track.sections.push({ stage, title, pass, start: secStart, end, ...extra });
    s = end;
  };
  const orb = (at: number, x: number, y = 1) => track.orbs.push({ s: at, x, y, taken: false });

  addSec("loop", ctx.theme === "training" ? "Update" : ctx.theme === "quantize" ? "Next chunk" : "Append", (secStart) => {
    const len = v * 1.8 * ctx.appendScale;
    for (let at = secStart + 5; at < secStart + len - 5; at += 3) orb(at, laneX(ctx.lastLane));
    return secStart + len;
  });

  addSec("embed", ctx.theme === "training" ? "Embed + Position" : ctx.theme === "quantize" ? "Round" : "Embed", (secStart) => {
    const before = track.orbs.length;
    const len = v * 3.2 * ctx.embedScale;
    const wave = Math.max(34, v * 2.5);
    const phase = rng() < 0.5 ? 0 : Math.PI;
    const x = (at: number) => Math.sin(((at - secStart) / wave) * Math.PI * 2 + phase) * LANE;
    const from = secStart + v * 0.7;
    const to = secStart + len - v * 0.4;
    for (let at = from; at < to; at += 3) orb(at, x(at));
    let k = 0;
    for (let at = from + v * 0.5; at < to; at += Math.max(v * 0.62, 9)) {
      const near = Math.round(x(at) / LANE) + 1;
      track.solutions.push({ s: at, lane: near });
      ctx.lastLane = near;
      if (near !== 1 && k++ % 2 === 0) track.obstacles.push({ kind: "wall", s: at, lane: 2 - near, label: labelFor("embed", rng), done: false });
    }
    if (ctx.theme !== "quantize" && rng() < 0.55) track.pickups.push({ kind: "cache", s: secStart + len - v * 0.45, lane: ctx.lastLane, label: "KV", done: false });
    ctx.lastWasMove = false;
    track.sections[track.sections.length - 1].dims = track.orbs.length - before;
    return secStart + len;
  });

  {
    const q = recentKey(ctx);
    addSec("attend", ctx.theme === "training" ? "Attention" : ctx.theme === "quantize" ? "Clip" : "Attend", (secStart) => {
      const at = secStart + v * diff.read;
      row(ctx, track, secStart + v * diff.read * 0.36, "attend", true);
      const correct = Math.floor(rng() * 3);
      const all = [q.key, q.others[0], q.others[1]];
      const weights = [0.84, 0.1, 0.06];
      const options: GateOption[] = [];
      for (let l = 0; l < 3; l++) {
        const src = l === correct ? 0 : l < correct ? 1 : 2;
        options.push({ label: all[src], weight: weights[src] });
      }
      track.gates.push({
        kind: "attend", s: at, options, correct, index: 0, picked: null,
        ask:
          ctx.theme === "training"
            ? ["Q·K: which key matches the query?", "softmax: which value is gathered?", "Which earlier token feeds this one?"][pass % 3]
            : ctx.theme === "quantize"
              ? pass % 2
                ? "Scale: which value fits the step grid?"
                : "Clip: which value fits the range?"
              : "What was the last token?",
      });
      track.solutions.push({ s: at, lane: correct });
      ctx.lastLane = correct;
      ctx.lastWasMove = false;
      return at + v * 0.7;
    });
  }

  addSec("transform", ctx.theme === "training" ? "Feed-forward" : ctx.theme === "quantize" ? "Quantize" : "Transform", (secStart) => {
    const gap = v * diff.row;
    let at = secStart + v * 0.8;
    const rows = diff.rows;
    const skipAt = rows >= 5 ? 1 + Math.floor(rng() * (rows - 4)) : -1;
    for (let i = 0; i < rows; i++) {
      row(ctx, track, at, "transform", i < skipAt || i >= skipAt + 3 || skipAt < 0);
      if (i === skipAt - 1) {
        const from = at + gap * 0.5;
        const flight = gap * 3;
        track.pickups.push({ kind: "skip", s: from, lane: ctx.lastLane, label: "SKIP", flight, done: false });
        for (let k = 2; k < 13; k++) {
          const u = k / 14;
          orb(from + flight * u, laneX(ctx.lastLane), 1 + 6.6 * 4 * u * (1 - u));
        }
      } else if (rng() < 0.5) {
        const label = `+${(0.4 + rng() * 2.2).toFixed(1)}`;
        track.pickups.push({ kind: "positive", s: at + gap * 0.5, lane: ctx.lastLane, label, done: false });
      }
      at += gap;
    }
    return at;
  });

  addSec("sample", ctx.theme === "training" ? "Loss" : ctx.theme === "quantize" ? "Quality check" : "Sample", (secStart) => {
    addSampleGate(track, ctx, secStart, pass, preds, ctx.theme === "training" ? "Head: pick the prediction that cuts loss" : ctx.theme === "quantize" ? "Quality check: pick the closest output" : "Pick the most likely token", ctx.theme === "training" ? ctx.targets?.[pass - ctx.seedCount] : undefined);
    return secStart + v * 0.5;
  });
}
