/**
 * Build helpers for Live Inference mode.
 *
 * Unlike classic levels, the next sample token is not known ahead of time —
 * it depends on which candidate the player picks. The engine starts with a
 * prefill track for the seed prompt plus one decode pass built from an
 * initial set of candidates, and after each sample gate calls `appendPass`
 * to add the next decode pass using candidates fetched (server or local)
 * while the player was still running the previous one.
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

function addSampleGate(track: Track, ctx: PassCtx, secStart: number, pass: number, preds: Candidate[]): { s: number; correct: number } {
  const { v, diff, rng } = ctx;
  const at = secStart + v * (diff.read * 0.8);
  if (rng() < diff.clutter * 0.5) row(ctx, track, secStart + v * diff.read * 0.3, "sample", true);
  while (preds.length < 3) preds.push({ token: ".", p: 0.05 });
  const order = [0, 1, 2];
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  const options: GateOption[] = [];
  let correct = 0;
  for (let l = 0; l < 3; l++) {
    const src = order[l];
    options.push({ label: show(preds[src].token), weight: preds[src].p });
    if (src === 0) correct = l;
  }
  track.gates.push({ kind: "sample", s: at, options, correct, ask: "Pick the most likely token", index: pass, picked: null });
  track.solutions.push({ s: at, lane: correct });
  ctx.lastLane = correct;
  ctx.lastWasMove = false;
  track.level.output.push(preds[0].token as never);
  return { s: at, correct };
}

function makeLiveDiff(): Difficulty {
  // Gentle difficulty aligned with early-classic levels; same as level 1 but slightly more clutter.
  return {
    speed: 16.5, gate: 2.1, read: 3.4, row: 1.08, rows: 6, clutter: 0.3, topP: 0.66,
    temperature: 0.1, hint: 0.8, trickyTokens: 0.25, movers: 0.1,
  };
}

export function initialPredict(tokens: string[]): Candidate[] {
  const clean = tokens.filter((t) => !/^\s*$/.test(t));
  return model().predict(clean, 3);
}

export async function fetchCandidates(tokens: string[], signal?: AbortSignal, timeoutMs = 6500): Promise<{ candidates: Candidate[]; source: "local" | "remote" }> {
  try {
    const ctrl = signal ? undefined : new AbortController();
    const to = setTimeout(() => ctrl?.abort(), timeoutMs);
    const r = await fetch("/api/next", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ context: tokens }),
      signal: signal ?? ctrl!.signal,
    });
    clearTimeout(to);
    if (!r.ok) throw new Error(`http ${r.status}`);
    const j = await r.json();
    if (!Array.isArray(j?.candidates) || j.candidates.length < 3) throw new Error("bad payload");
    return { candidates: j.candidates.slice(0, 3), source: j.source === "openai" ? "remote" : "local" };
  } catch {
    const clean = lmTokenize(tokens.join(""));
    return { candidates: model().predict(clean, 3), source: "local" };
  }
}

export function makeLiveTrack(seed: number, startingContext: string[], initialCandidates: Candidate[], maxPasses: number): Track & { _ctx: PassCtx; _maxPasses: number } {
  void maxPasses;
  const liveDiff: Difficulty = makeLiveDiff();
  const v = liveDiff.speed;
  const rng = makeRng(seed);
  const track: Track = {
    level: {
      name: "Live inference",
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
  const ctx: PassCtx = { v, rng, diff: liveDiff, lastLane: 1, lastWasMove: false, contextPieces: [...startingContext] };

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
    pushSection(track, { stage: "tokenize", title: "Tokenize", pass: 0, start, end });
    s = end;
  }

  buildDecodePass(track, ctx, s, startingContext.length, initialCandidates);
  track.finish = track.sections[track.sections.length - 1].end + v * 2;
  pushSection(track, { stage: "loop", title: "Append", pass: ctx.contextPieces.length, start: track.finish - v, end: track.finish + 3000, final: true });
  return Object.assign(track, { _ctx: ctx, _maxPasses: maxPasses });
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
  pushSection(track, { stage: "loop", title: "Append", pass: ctx.contextPieces.length, start: track.finish - ctx.v, end: track.finish + 3000, final: true });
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

  addSec("loop", "Append", (secStart) => {
    const len = v * 1.8;
    for (let at = secStart + 5; at < secStart + len - 5; at += 3) orb(at, laneX(ctx.lastLane));
    return secStart + len;
  });

  addSec("embed", "Embed", (secStart) => {
    const before = track.orbs.length;
    const len = v * 3.2;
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
    ctx.lastWasMove = false;
    track.sections[track.sections.length - 1].dims = track.orbs.length - before;
    return secStart + len;
  });

  {
    const q = recentKey(ctx);
    addSec("attend", "Attend", (secStart) => {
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
      track.gates.push({ kind: "attend", s: at, options, correct, ask: "What was the last token?", index: 0, picked: null });
      track.solutions.push({ s: at, lane: correct });
      ctx.lastLane = correct;
      ctx.lastWasMove = false;
      return at + v * 0.7;
    });
  }

  addSec("transform", "Transform", (secStart) => {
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

  addSec("sample", "Sample", (secStart) => {
    addSampleGate(track, ctx, secStart, pass, preds);
    return secStart + v * 0.5;
  });
}
