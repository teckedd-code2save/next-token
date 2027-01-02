import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { Sound } from "./audio";
import { show, type Stage } from "./levels";
import { bend, curved, faceMaterial, solid, textMaterial } from "./materials";
import { INK, PAPER, STAGE_COLOR } from "./palette";
import { buildChunk, buildRoad, buildSign, CHUNK, disposeChunk } from "./scenery";
import { buildTrack, LANE, laneX, makeRng, type Gate, type Obstacle, type Pickup, type Section, type Track } from "./track";
import { appendPass, makeLiveTrack, nextCandidates, quantizeChunk, type Candidate, type LiveStrategy } from "./liverun";

export type Mode = "classic" | "live" | "training" | "quantize";

export type Phase = "demo" | "play" | "pause" | "clear" | "over" | "replay";
export type Action = "left" | "right" | "jump" | "duck";
export type Hint = "lane" | "jump" | "duck" | null;

export const MAX_HEALTH = 4;
export const MAX_MULT = 8;

export interface Picked {
  text: string;
  expected: string;
  ok: boolean;
}

/** One resolved gate, kept so a run can be replayed "under the hood". */
export interface GateLogEntry {
  kind: "tokenize" | "attend" | "sample";
  stage: Stage;
  ask: string;
  labels: string[];
  weights: number[];
  picked: number;
  correct: number;
  /** Raw picked token (live sample gates). */
  token?: string;
}

/**
 * Everything needed to rebuild and re-watch a run exactly: the track seed,
 * the lane chosen at every gate, and (Live) the candidate set shown at each
 * sample gate, since those are sampled and would otherwise differ.
 */
export interface RunRecording {
  mode: Mode;
  levelIndex: number;
  /** Total sample passes for the stage (Live); 0 for Classic. */
  passes: number;
  seed: number;
  startingContext: string[];
  picks: { gate: number; lane: number }[];
  gates: GateLogEntry[];
  candidateSets: Candidate[][];
  /** Live/Training sampling strategy used for candidate sets. */
  strategy?: string;
  /** Live topic path the seed came from. */
  topic?: string;
  /** Quantize mode: the produced artifact (chunk-wise quantized weights). */
  quant?: { bits: number; scale: number; entries: { from: number; to: number }[]; meanErr: number };
}

export interface Snapshot {
  phase: Phase;
  mode: Mode;
  levelIndex: number;
  score: number;
  mult: number;
  health: number;
  stage: Stage;
  pass: number;
  passes: number;
  ask: string;
  tokens: string[];
  tokenized: number;
  output: Picked[];
  /** Upcoming gate, for the lane strip on narrow screens. */
  gate: { id: number; labels: string[]; pct: number[] | null } | null;
  lane: number;
  dims: { got: number; total: number } | null;
  toast: { id: number; text: string; bad: boolean } | null;
  hint: Hint;
  choices: { right: number; total: number };
  bonus: number;
  /** Live mode only: how the current candidates were produced. */
  liveInfo: string | null;
  liveMs: number;
  /** Stored KV-cache reveals waiting for the next gate (Live/Training). */
  cache: number;
  /** Training only: current loss (lower is better). 0 in other modes. */
  loss: number;
  /** Quantize only: mean absolute quantization error so far. */
  qerror: number;
  /** The run so far, for replay. Null in the title-screen demo. */
  recording: RunRecording | null;
  /** Replay mode only: a caption line for the HUD. */
  replayInfo: string | null;
}

const VIEW = 125;
const GRAVITY = 42;
const JUMP = 14.4;
const TAIL = 7;

const BOX = new THREE.BoxGeometry(1, 1, 1);
const BAR = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);
const PLANE = new THREE.PlaneGeometry(1, 1);

interface Live {
  s: number;
  obj: THREE.Object3D;
  dispose?: () => void;
}

interface Particle {
  p: THREE.Vector3;
  v: THREE.Vector3;
  r: THREE.Vector3;
  size: number;
  life: number;
  max: number;
}

interface Popup {
  mesh: THREE.Mesh;
  life: number;
  /** Offset from the player, so a lane change never runs into it. */
  side: number;
}

export class Engine {
  readonly sound = new Sound();
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(46, 1, 0.6, 260);
  private world = new THREE.Group();
  private fog = new THREE.Fog("#f7bd3f", 48, VIEW);
  private sky = new THREE.Color(STAGE_COLOR.tokenize.sky);
  private raf = 0;
  private last = 0;
  private time = 0;
  private portrait = false;
  private calm = false;
  /** 0 = full quality. Rises if the device can't keep up. */
  private economy = 0;
  private frameTime = 1 / 60;
  private frameCheck = 0;

  private track!: Track;
  private mode: Mode = "classic";
  private phase: Phase = "demo";
  private levelIndex = 0;
  private liveMaxPasses = 6;
  private dist = 0;
  private speed = 0;
  private slow = 1;
  private score = 0;
  private mult = 1;
  private health = MAX_HEALTH;
  private bonus = 0;
  private tokenized = 0;
  private output: Picked[] = [];
  private choices = { right: 0, total: 0 };
  private dimsGot = 0;
  private toast: Snapshot["toast"] = null;
  private toastUntil = 0;
  private toastId = 0;
  private hint: Hint = null;
  private hintsShown = new Map<Hint, number>();
  private hintRow = -1;
  private section!: Section;

  private lane = 1;
  private x = 0;
  private y = 0;
  private vy = 0;
  private duck = 0;
  private duckQueued = false;
  private jumpBuffer = 0;
  private invulnerable = 0;
  private shake = 0;
  private flight: { start: number; len: number } | null = null;
  private squash = 0;

  private player = new THREE.Group();
  private body: THREE.Mesh;
  private face: THREE.Mesh;
  private legs: THREE.Mesh[] = [];
  private tail: { mesh: THREE.Group; face: THREE.Mesh; pop: number }[] = [];
  private context: string[] = [];
  private path: { d: number; x: number; y: number }[] = [];

  private live: Live[] = [];
  private obstacleMeshes = new Map<Obstacle, THREE.Object3D>();
  private pickupMeshes = new Map<Pickup, THREE.Object3D>();
  private gateMeshes = new Map<Gate, { group: THREE.Group; panels: THREE.Group[]; bars: THREE.Mesh[]; pcts: THREE.Mesh[] }>();
  private spawned = { section: 0, chunkAt: 0, chunkSection: 0, obstacle: 0, pickup: 0, gate: 0 };
  private rng = makeRng(1);

  private orbs: THREE.InstancedMesh;
  private bits: THREE.InstancedMesh;
  private particles: Particle[] = [];
  private bitCursor = 0;
  private popups: Popup[] = [];
  private beams: THREE.Mesh[] = [];
  private light: THREE.DirectionalLight;

  private lastJson = "";
  private m = new THREE.Matrix4();
  private q = new THREE.Quaternion();
  private e = new THREE.Euler();
  private sc = new THREE.Vector3();

  constructor(
    private canvas: HTMLCanvasElement,
    private emit: (s: Snapshot) => void,
  ) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.shadowMap.enabled = true;
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.scene.fog = this.fog;
    this.scene.background = this.sky;
    this.calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    this.scene.add(new THREE.HemisphereLight("#ffffff", "#e9dcd0", 2.15));
    this.light = new THREE.DirectionalLight("#fffaf0", 1.75);
    this.light.position.set(-7, 16, 9);
    this.light.target.position.set(0, 0, -14);
    this.light.castShadow = true;
    this.light.shadow.mapSize.set(2048, 2048);
    const cam = this.light.shadow.camera;
    cam.left = -14;
    cam.right = 14;
    cam.top = 34;
    cam.bottom = -22;
    cam.near = 1;
    cam.far = 70;
    this.light.shadow.bias = -0.0006;
    this.light.shadow.normalBias = 0.03;
    this.scene.add(this.light, this.light.target, this.world);

    // Player: a token on legs.
    const white = solid(PAPER);
    this.body = new THREE.Mesh(new RoundedBoxGeometry(1.9, 1.3, 1.2, 3, 0.16), white);
    this.body.castShadow = true;
    this.body.position.y = 0.95;
    this.face = new THREE.Mesh(PLANE, textMaterial("text", { w: 512, h: 320, size: 230 }));
    this.face.scale.set(1.8, 1.12, 1);
    this.face.position.set(0, 0.95, 0.615);
    this.face.renderOrder = 5;
    this.player.add(this.body, this.face);
    for (const lx of [-0.45, 0.45]) {
      const leg = new THREE.Mesh(BOX, solid(INK));
      leg.scale.set(0.34, 0.5, 0.4);
      leg.position.set(lx, 0.22, 0);
      leg.castShadow = true;
      this.legs.push(leg);
      this.player.add(leg);
    }
    this.player.traverse((o) => (o.renderOrder = Math.max(2, o.renderOrder)));
    this.scene.add(this.player);

    const tile = new RoundedBoxGeometry(1.75, 0.3, 1.05, 2, 0.09);
    for (let i = 0; i < TAIL; i++) {
      const g = new THREE.Group();
      const b = new THREE.Mesh(tile, white);
      b.castShadow = true;
      const f = new THREE.Mesh(PLANE, textMaterial("", { w: 512, h: 288, size: 200 }));
      f.rotation.x = -Math.PI / 2;
      f.scale.set(1.65, 0.93, 1);
      f.position.y = 0.16;
      f.renderOrder = 4;
      g.add(b, f);
      g.visible = false;
      this.scene.add(g);
      this.tail.push({ mesh: g, face: f, pop: 0 });
    }

    this.orbs = new THREE.InstancedMesh(new THREE.SphereGeometry(0.34, 14, 10), white, 130);
    this.orbs.frustumCulled = false;
    this.orbs.castShadow = true;
    this.world.add(this.orbs);

    this.bits = new THREE.InstancedMesh(BOX, curved(new THREE.MeshLambertMaterial({ color: PAPER })), 260);
    this.bits.frustumCulled = false;
    const wht = new THREE.Color(PAPER);
    for (let i = 0; i < 260; i++) {
      this.bits.setColorAt(i, wht);
      this.particles.push({ p: new THREE.Vector3(), v: new THREE.Vector3(), r: new THREE.Vector3(), size: 0, life: 0, max: 1 });
    }
    this.world.add(this.bits);

    // Attention beams from the query (player) to each key.
    for (let i = 0; i < 3; i++) {
      const geo = new THREE.BufferGeometry();
      const n = 26;
      geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 2 * 3), 3).setUsage(THREE.DynamicDrawUsage));
      const idx: number[] = [];
      for (let k = 0; k < n - 1; k++) idx.push(k * 2, k * 2 + 1, k * 2 + 2, k * 2 + 1, k * 2 + 3, k * 2 + 2);
      geo.setIndex(idx);
      const mat = curved(
        // Opaque and drawn before blocks, so a beam never covers a label.
        new THREE.MeshBasicMaterial({ color: "#ffe9e2", side: THREE.DoubleSide, depthWrite: false }),
      );
      const mesh = new THREE.Mesh(geo, mat);
      mesh.frustumCulled = false;
      mesh.visible = false;
      mesh.renderOrder = 1;
      this.scene.add(mesh);
      this.beams.push(mesh);
    }

    this.demo();
    this.resize();
    this.last = performance.now();
    this.raf = requestAnimationFrame(this.frame);
  }

  // ---------- Public API ----------

  demo() {
    this.mode = "classic";
    this.load(Math.floor(Math.random() * 6), 0);
    this.phase = "demo";
  }

  start(levelIndex: number, score: number) {
    this.sound.unlock();
    this.mode = "classic";
    this.load(levelIndex, score);
    this.phase = "play";
  }

  /** Start a live stage with the given seed prompt tokens. */
  startLive(startingContext: string[], score: number, maxPasses = 4, levelIndex = 0, strategy: LiveStrategy = "balanced", topic = "story") {
    this.sound.unlock();
    this.mode = "live";
    this.liveMaxPasses = maxPasses;
    this.liveStrategy = strategy;
    this.liveTopic = topic;
    // Every pass is predicted by the in-browser model, synchronously, so
    // there is no startup delay and no network wait at any point.
    const t0 = performance.now();
    const init = nextCandidates(startingContext, Math.random, strategy);
    this.liveMs = Math.max(1, Math.round(performance.now() - t0));
    this.loadLive(startingContext, score, init, maxPasses, levelIndex);
    this.phase = "play";
  }

  /** Start a training stage: the same runner loop, themed as learning a
   *  sentence over an epoch (dataset → forward → loss → backward → update). */
  startTraining(startingContext: string[], score: number, maxPasses = 6, levelIndex = 0, strategy: LiveStrategy = "balanced") {
    this.sound.unlock();
    this.mode = "training";
    this.liveMaxPasses = maxPasses;
    this.liveStrategy = strategy;
    this.liveTopic = "story";
    const t0 = performance.now();
    const init = nextCandidates(startingContext, Math.random, strategy);
    this.liveMs = Math.max(1, Math.round(performance.now() - t0));
    this.loadLive(startingContext, score, init, maxPasses, levelIndex, undefined, undefined, "training");
    this.phase = "play";
  }

  /** Start a quantization stage: compress a trained model chunk by chunk
   *  (weights → round → clip → store small → quality check → ship). */
  startQuantize(startingContext: string[], score: number, maxPasses = 6, levelIndex = 0, strategy: LiveStrategy = "balanced") {
    this.sound.unlock();
    this.mode = "quantize";
    this.liveMaxPasses = maxPasses;
    this.liveStrategy = strategy;
    this.liveTopic = "model";
    const t0 = performance.now();
    const init = nextCandidates(startingContext, Math.random, strategy);
    this.liveMs = Math.max(1, Math.round(performance.now() - t0));
    this.loadLive(startingContext, score, init, maxPasses, levelIndex, undefined, undefined, "quantize");
    this.phase = "play";
  }

  /**
   * Re-watch a finished run under the hood: same track seed, the player's
   * own gate picks (and, for Live, the exact candidate sets shown), played
   * back slowly by the autopilot with narration on every gate. Replay never
   * loses coherence — wrong picks are shown, not punished — and finishing
   * the track returns to the menu.
   */
  startReplay(rec: RunRecording) {
    if (!rec) return;
    this.sound.unlock();
    if (rec.mode === "classic") {
      this.mode = "classic";
      this.load(rec.levelIndex, 0, rec.seed, rec);
    } else {
      const training = rec.mode === "training";
      const quantize = rec.mode === "quantize";
      this.mode = training ? "training" : quantize ? "quantize" : "live";
      this.liveMaxPasses = rec.passes || 6;
      this.liveStrategy = (rec.strategy as LiveStrategy) ?? "balanced";
      this.liveTopic = rec.topic ?? "story";
      const init = rec.candidateSets[0] ?? nextCandidates(rec.startingContext, Math.random, this.liveStrategy);
      this.loadLive(rec.startingContext, 0, init.map((c) => ({ ...c })), this.liveMaxPasses, rec.levelIndex, rec.seed, rec, training ? "training" : quantize ? "quantize" : "inference");
    }
    this.phase = "replay";
    this.lastJson = "";
  }

  private liveCandidates: Candidate[] = [];
  /** Raw token the player just picked, not yet appended to the live track. */
  private livePendingToken: string | null = null;
  /** Wall time of the most recent in-browser prediction, shown in the HUD. */
  private liveMs = 1;
  private liveStrategy: LiveStrategy = "balanced";
  private liveTopic = "story";
  /** Training: current loss, driven down by right picks, up by wrong ones. */
  private loss = 2.4;
  /** Quantize: running mean absolute quantization error. */
  private qErrSum = 0;
  private qErrCount = 0;
  private qAttendOk = true;
  private modeTint = new THREE.Color(0xffffff);
  private tmpColor = new THREE.Color();
  /** KV-cache reveals banked from pickups, spent on the next gate. */
  private cacheReveals = 0;

  // ----- Replay recording -----
  private recording: RunRecording | null = null;
  private replaying = false;
  private replayResolved = 0;

  private newRecording(mode: Mode, levelIndex: number, seed: number, startingContext: string[] = [], passes = 0): RunRecording {
    return { mode, levelIndex, passes, seed, startingContext: [...startingContext], picks: [], gates: [], candidateSets: [] };
  }

  /** Predict the candidates for the next pass from the context including the
   *  player's actual pick. Runs against the local model, no network. */
  private computeNextCandidates(rawToken: string) {
    // Index of the pass being prepared (0-based sample index). During play
    // we predict and record it; during replay we reuse the recorded set so
    // the player sees the identical candidates again.
    const upcoming = this.output.length;
    if (this.replaying) {
      const recorded = this.recording?.candidateSets[upcoming];
      if (recorded?.length) {
        this.liveCandidates = recorded.map((c) => ({ ...c }));
        return;
      }
    }
    const ctx = (this.track as Track & { _ctx: { contextPieces: string[] } })._ctx;
    const t0 = performance.now();
    this.liveCandidates = nextCandidates([...ctx.contextPieces, rawToken], Math.random, this.liveStrategy);
    this.liveMs = Math.max(1, Math.round(performance.now() - t0));
    if (!this.replaying && this.recording) {
      this.recording.candidateSets[upcoming] = this.liveCandidates.map((c) => ({ ...c }));
    }
  }

  /** Called from the update loop: once the next pass' candidates are ready
   *  and the player is almost at the end of the built track, extend it. */
  private maybeExtendLive() {
    if ((this.mode !== "live" && this.mode !== "training" && this.mode !== "quantize") || (this.phase !== "play" && this.phase !== "replay")) return;
    if (this.dist < this.track.finish - this.track.diff.speed * 2.5) return;
    if (this.output.length >= this.liveMaxPasses) return;
    if (this.livePendingToken === null) return;
    if (!this.liveCandidates.length) this.computeNextCandidates(this.livePendingToken);
    const cands = this.liveCandidates;
    const token = this.livePendingToken;
    this.liveCandidates = [];
    this.livePendingToken = null;
    appendPass(this.track, token, cands);
    this.spawned.section = Math.min(this.spawned.section, this.track.sections.length - 5);
    this.spawned.chunkSection = Math.min(this.spawned.chunkSection, this.track.sections.length - 5);
  }

  pause() {
    if (this.phase === "play") this.phase = "pause";
  }

  resume() {
    if (this.phase !== "pause") return;
    this.sound.unlock();
    this.phase = "play";
  }

  input(a: Action) {
    if (this.phase === "play") this.act(a);
  }

  resize() {
    const w = this.canvas.clientWidth || window.innerWidth;
    const h = this.canvas.clientHeight || window.innerHeight;
    this.portrait = w / h < 0.85;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, [this.portrait ? 2 : 1.75, 1.25, 1][this.economy]));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.clearWorld();
    this.renderer.dispose();
  }

  // ---------- Setup ----------

  private clearWorld() {
    for (const l of this.live) {
      this.world.remove(l.obj);
      l.dispose?.();
    }
    this.live = [];
    this.obstacleMeshes.clear();
    this.pickupMeshes.clear();
    this.gateMeshes.clear();
    this.popups.forEach((p) => this.scene.remove(p.mesh));
    this.popups = [];
    this.particles.forEach((p) => (p.life = 0));
  }

  private load(levelIndex: number, score: number, seed?: number, rec?: RunRecording) {
    this.clearWorld();
    this.levelIndex = levelIndex;
    const trackSeed = seed ?? Math.floor(Math.random() * 1e9);
    this.replaying = !!rec;
    this.replayResolved = 0;
    this.recording = rec ?? this.newRecording("classic", levelIndex, trackSeed);
    this.track = buildTrack(levelIndex, trackSeed);
    this.prepareTrack(levelIndex, score);
    // Runway behind the starting line.
    const road = buildRoad("tokenize", -30, this.track.sections[0].start);
    this.world.add(road);
    this.live.push({ s: this.track.sections[0].start, obj: road, dispose: road.userData.dispose });
  }

  private loadLive(startingContext: string[], score: number, initialCandidates: Candidate[], maxPasses: number, levelIndex: number, seed?: number, rec?: RunRecording, theme: "inference" | "training" | "quantize" = "inference") {
    this.clearWorld();
    this.levelIndex = levelIndex;
    this.liveCandidates = [];
    this.livePendingToken = null;
    const trackSeed = seed ?? Math.floor(Math.random() * 1e9);
    this.replaying = !!rec;
    this.replayResolved = 0;
    if (rec) {
      this.recording = rec;
    } else {
      this.recording = this.newRecording(theme === "training" ? "training" : theme === "quantize" ? "quantize" : "live", levelIndex, trackSeed, startingContext, maxPasses);
      this.recording.strategy = this.liveStrategy;
      this.recording.topic = this.liveTopic;
      this.recording.candidateSets = [initialCandidates.map((c) => ({ ...c }))];
    }
    const live = makeLiveTrack(trackSeed, startingContext, initialCandidates, maxPasses, levelIndex, theme);
    this.track = live;
    this.prepareTrack(levelIndex, score);
    this.setFace(startingContext[startingContext.length - 1] ?? "text");
    this.sky.set(STAGE_COLOR.tokenize.sky);
    const road = buildRoad("tokenize", -30, this.track.sections[0].start);
    this.world.add(road);
    this.live.push({ s: this.track.sections[0].start, obj: road, dispose: road.userData.dispose });
  }

  private prepareTrack(levelIndex: number, score: number) {
    this.rng = makeRng(levelIndex + 7);
    this.spawned = { section: 0, chunkAt: this.track.sections[0].start, chunkSection: 0, obstacle: 0, pickup: 0, gate: 0 };
    this.section = this.track.sections[0];
    // The generator adds pickups and rows out of order within a section.
    this.track.obstacles.sort((a, b) => a.s - b.s);
    this.track.pickups.sort((a, b) => a.s - b.s);
    this.track.solutions.sort((a, b) => a.s - b.s);
    this.dist = 0;
    this.speed = this.track.diff.speed * 0.5;
    this.slow = 1;
    this.score = score;
    this.mult = 1;
    this.health = MAX_HEALTH;
    this.bonus = 0;
    this.tokenized = 0;
    this.output = [];
    this.choices = { right: 0, total: 0 };
    this.dimsGot = 0;
    this.toast = null;
    this.hint = null;
    this.hintRow = -1;
    this.cacheReveals = 0;
    this.loss = 2.4;
    this.qErrSum = 0;
    this.qErrCount = 0;
    this.qAttendOk = true;
    this.modeTint.setHex(this.mode === "training" ? 0xd9914a : this.mode === "quantize" ? 0x8a5fd6 : this.mode === "live" ? 0x4a90d9 : 0xffffff);
    this.hintsShown.clear();
    this.lane = 1;
    this.x = this.y = this.vy = this.duck = this.jumpBuffer = this.invulnerable = this.shake = this.squash = 0;
    this.duckQueued = false;
    this.flight = null;
    this.context = [];
    this.path = [];
    if (this.mode === "classic") this.setFace("text");
  }

  private setFace(text: string) {
    this.face.material = textMaterial(text, { w: 512, h: 320, size: 230 });
  }

  // ---------- Input ----------

  private act(a: Action) {
    if (a === "left" || a === "right") {
      const next = Math.max(0, Math.min(2, this.lane + (a === "left" ? -1 : 1)));
      if (next !== this.lane) {
        this.lane = next;
        this.fx(() => this.sound.lane());
      }
    } else if (a === "jump") {
      this.jumpBuffer = 0.16;
      this.duckQueued = false;
    } else if (this.flight) {
      return;
    } else if (this.y > 0.02) {
      this.vy = Math.min(this.vy, -28);
      this.duckQueued = true;
    } else {
      this.duck = 0.62;
      this.fx(() => this.sound.duck());
    }
  }

  private fx(play: () => void) {
    if (this.phase === "play") play();
  }

  /** The title-screen run plays itself with the generator's own solutions.
   *  In replay, gate solutions are overridden with the lane the player
   *  actually picked, so the re-watch shows their choices, right or wrong. */
  private autopilot() {
    const sol = this.track.solutions.find((o) => o.s > this.dist - 1.25);
    if (!sol || this.flight) return;
    let targetLane = sol.lane;
    if (this.replaying && this.recording) {
      const gate = this.track.gates.find((g) => g.s === sol.s);
      if (gate) {
        const idx = this.track.gates.indexOf(gate);
        const pick = this.recording.picks.find((p) => p.gate === idx);
        if (pick) targetLane = pick.lane;
      }
    }
    const eta = (sol.s - this.dist) / this.speed;
    if (eta < 0.95 && this.lane !== targetLane) this.act(targetLane < this.lane ? "left" : "right");
    if (sol.move === "jump" && eta < 0.3 && eta > 0.1 && this.y < 0.02) this.act("jump");
    if (sol.move === "duck" && eta < 0.25 && this.duck <= 0) this.act("duck");
  }

  // ---------- Frame ----------

  private frame = (now: number) => {
    this.raf = requestAnimationFrame(this.frame);
    const raw = (now - this.last) / 1000;
    const dt = Math.min(0.05, raw);
    this.last = now;
    if (raw < 0.25) this.adapt(raw);
    if (this.phase !== "pause") this.update(dt);
    this.draw(dt);
    this.publish();
  };

  /** Drops resolution, then shadows, when frames stay slow for two seconds. */
  private adapt(raw: number) {
    this.frameTime += (raw - this.frameTime) * 0.04;
    this.frameCheck = this.frameTime > 0.024 ? this.frameCheck + raw : 0;
    if (this.frameCheck < 2 || this.economy >= 2) return;
    this.frameCheck = 0;
    this.economy++;
    if (this.economy === 2) this.light.castShadow = false;
    this.resize();
  }

  private update(dt: number) {
    this.time += dt;
    const { diff } = this.track;
    const moving = this.phase === "play" || this.phase === "demo" || this.phase === "replay";

    this.slow = Math.min(1, this.slow + dt * 0.55);
    const target =
      this.phase === "over"
        ? 0
        : this.phase === "clear"
          ? 7
          : diff.speed * (1 + Math.min(0.12, this.section.pass * 0.03)) * this.slow * (this.phase === "replay" ? 0.55 : 1);
    this.speed += (target - this.speed) * (1 - Math.exp(-dt * (this.phase === "over" ? 2.4 : 5)));
    const prev = this.dist;
    this.dist += this.speed * dt;

    if (this.phase === "demo" || this.phase === "replay") this.autopilot();

    // Player movement
    this.x += (laneX(this.lane) - this.x) * (1 - Math.exp(-dt * 17));
    this.jumpBuffer -= dt;
    this.invulnerable -= dt;
    this.duck -= dt;
    this.shake = Math.max(0, this.shake - dt * 2.6);
    this.squash *= Math.exp(-dt * 9);
    if (this.flight) {
      const u = (this.dist - this.flight.start) / this.flight.len;
      if (u >= 1) {
        this.flight = null;
        this.y = 0;
        this.vy = 0;
        this.squash = 0.35;
        this.invulnerable = Math.max(this.invulnerable, 0.35);
      } else this.y = 6.6 * 4 * u * (1 - u);
    } else {
      if (this.y <= 0.02 && this.jumpBuffer > 0) {
        this.vy = JUMP;
        this.y = 0.03;
        this.jumpBuffer = 0;
        this.duck = 0;
        this.squash = -0.25;
        this.fx(() => this.sound.jump());
      }
      if (this.y > 0.02) {
        this.vy -= GRAVITY * dt;
        this.y += this.vy * dt;
        if (this.y <= 0.02) {
          this.y = 0;
          this.vy = 0;
          this.squash = 0.25;
          if (this.duckQueued) {
            this.duckQueued = false;
            this.duck = 0.5;
          }
        }
      }
    }
    this.path.unshift({ d: this.dist, x: this.x, y: this.y });
    while (this.path.length > 2 && this.path[this.path.length - 1].d < this.dist - 16) this.path.pop();

    if (moving) {
      this.enterSections();
      this.collide(prev);
      this.updateHint();
      this.maybeExtendLive();
      if (this.dist >= this.track.finish) this.finish();
    }
    this.spawn();
    if (this.phase === "play") this.sound.music(this.section.stage, diff.speed);
    if (this.toast && this.time > this.toastUntil) this.toast = null;
  }

  private enterSections() {
    const { sections } = this.track;
    let i = sections.indexOf(this.section);
    while (i < sections.length - 1 && this.dist >= sections[i].end) {
      const old = sections[i++];
      this.section = sections[i];
      if (old.stage === "embed" && old.dims && this.dimsGot >= old.dims * 0.9) {
        this.addScore(150, "Full vector");
        this.raiseMult();
      }
      this.dimsGot = 0;
      if (this.section.stage === "embed" && this.output.length > 0) {
        // The newest token is the only one that has to be processed again.
        this.setFace(this.output[this.output.length - 1]?.text ?? "text");
      }
    }
  }

  private collide(prev: number) {
    const t = this.track;
    const flying = !!this.flight;

    for (const o of t.orbs) {
      if (o.taken || o.s > this.dist + 1 || o.s < prev - 1) continue;
      if (Math.abs(o.x - this.x) < 1.6 && Math.abs(o.y - (this.y + 0.9)) < 1.7) {
        o.taken = true;
        this.score += 10 * this.mult;
        if (this.section.stage === "embed") this.dimsGot++;
        this.burst(o.x, o.y, o.s, 3, PAPER, 0.13);
        this.fx(() => this.sound.orb());
      }
    }

    for (const o of t.pickups) {
      if (o.done || o.s > this.dist + 0.9 || o.s < prev - 0.9) continue;
      if (flying || Math.abs(laneX(o.lane) - this.x) > 1.7 || this.y > 1.8) continue;
      o.done = true;
      if (o.kind === "skip") {
        this.flight = { start: this.dist, len: o.s + o.flight! - this.dist };
        this.duck = 0;
        this.say("Skip connection: over the whole layer", false);
        this.fx(() => this.sound.launch());
        continue;
      }
      this.remove(this.pickupMeshes.get(o));
      this.burst(laneX(o.lane), 1.2, o.s, 14, PAPER, 0.26);
      if (o.kind === "cache") {
        this.cacheReveals++;
        this.addScore(25);
        this.say("KV cache stored — next gate revealed", false);
      } else if (o.kind === "norm") {
        if (this.health < MAX_HEALTH) {
          this.health++;
          this.say("Layer norm: coherence restored", false);
        }
        this.addScore(50);
      } else this.addScore(25);
      this.fx(() => this.sound.positive());
    }

    for (const g of t.gates) {
      if (g.picked !== null || g.s - 0.7 > this.dist) continue;
      this.resolveGate(g);
    }

    if (flying || this.invulnerable > 0) return;
    const height = this.duck > 0 ? 0.85 : 1.55;
    for (const o of t.obstacles) {
      if (o.done || o.s > this.dist + 1.15 || o.s < prev - 1) continue;
      const near = Math.abs(this.obstacleX(o) - this.x) < (o.kind === "wall" ? 1.75 : 1.65);
      if (!near) continue;
      const hit = o.kind === "wall" ? this.y < 3.2 : o.kind === "low" ? this.y < 0.8 : this.y + height > 1.35;
      if (!hit) continue;
      o.done = true;
      this.remove(this.obstacleMeshes.get(o));
      this.burst(this.obstacleX(o), 1.4, o.s, 26, INK, 0.45);
      this.damage(true);
      break;
    }
  }

  private obstacleX(o: Obstacle) {
    if (o.from === undefined) return laneX(o.lane);
    const eta = (o.s - this.dist) / Math.max(8, this.track.diff.speed);
    const u = Math.max(0, Math.min(1, (1.75 - eta) / 0.75));
    return laneX(o.from) + (laneX(o.lane) - laneX(o.from)) * u * u * (3 - 2 * u);
  }

  /** Quantize mode: compress this pass's weight chunk onto the bit grid
   *  and record it in the produced artifact. A botched clip gate clamps the
   *  range (more error); a botched quality check knocks the biggest weight
   *  one step off the grid. */
  private finalizeQuantChunk(passIdx: number, sampleOk: boolean) {
    if (this.replaying || !this.recording) return;
    const ctx = (this.track as Track & { _ctx: { qWeights?: number[][] } })._ctx;
    const weights = ctx.qWeights?.[passIdx];
    if (!weights) return;
    const bits = this.levelIndex === 0 ? 8 : 4;
    const res = quantizeChunk(weights, bits, !this.qAttendOk);
    const out = [...res.out];
    if (!sampleOk && out.length) {
      let mi = 0;
      for (let i = 1; i < out.length; i++) if (Math.abs(out[i]) > Math.abs(out[mi])) mi = i;
      out[mi] += res.scale;
    }
    let err = 0;
    const entries = weights.map((w, i) => {
      err += Math.abs(out[i] - w);
      return { from: w, to: +out[i].toFixed(3) };
    });
    err /= Math.max(1, weights.length);
    this.qErrSum += err;
    this.qErrCount++;
    if (!this.recording.quant) this.recording.quant = { bits, scale: res.scale, entries: [], meanErr: 0 };
    this.recording.quant.bits = bits;
    this.recording.quant.scale = res.scale;
    this.recording.quant.entries.push(...entries);
    this.recording.quant.meanErr = this.qErrSum / Math.max(1, this.qErrCount);
  }

  private resolveGate(g: Gate) {
    const lane = Math.max(0, Math.min(2, Math.round(this.x / LANE) + 1));
    g.picked = lane;
    const ok = lane === g.correct;
    const label = this.gateLabels(g)[lane];
    const right = this.gateLabels(g)[g.correct];
    this.choices.total++;
    if (ok) this.choices.right++;
    if (this.cacheReveals > 0) this.cacheReveals--;
    if (this.mode === "training") {
      if (ok) this.loss = Math.max(0.05, this.loss * (g.kind === "sample" ? 0.78 : 0.9));
      else this.loss = Math.min(4, this.loss * (g.kind === "sample" ? 1.3 : 1.15));
    }
    if (g.kind === "attend") this.qAttendOk = ok;
    if (this.replaying) {
      this.replayResolved++;
    } else if (this.recording) {
      const gateIdx = this.track.gates.indexOf(g);
      this.recording.picks.push({ gate: gateIdx, lane });
      this.recording.gates.push({
        kind: g.kind,
        stage: this.section.stage,
        ask: g.ask,
        labels: this.gateLabels(g),
        weights: g.options.map((o) => o.weight),
        picked: lane,
        correct: g.correct,
        token: g.options[lane]?.token,
      });
    }

    const mesh = this.gateMeshes.get(g);
    if (mesh) {
      mesh.panels[lane].visible = false;
      if (mesh.bars[lane]) mesh.bars[lane].visible = false;
      if (mesh.pcts[lane]) mesh.pcts[lane].visible = false;
    }
    this.burst(laneX(lane), 1.8, g.s, 30, ok ? PAPER : INK, 0.42);

    if (g.kind === "tokenize") {
      this.tokenized = g.index + 1;
      this.append(right);
      this.setFace(right);
    } else if (g.kind === "sample") {
      this.output.push({ text: label, expected: right, ok });
      this.append(this.mode === "training" ? right : label);
      if (this.mode === "live" || this.mode === "training" || this.mode === "quantize") {
        const added = this.output.length;
        if (this.mode === "quantize") this.finalizeQuantChunk(added - 1, ok);
        // The raw token fed into the next pass: in training, teacher forcing
        // feeds back the TARGET token (ground truth), never the player's
        // pick — mistakes raise the loss but can't derail the context. In
        // inference the player's own pick is appended (autoregression).
        const raw = this.mode === "training" ? (g.options[g.correct]?.token ?? label) : (g.options[lane]?.token ?? label);
        if (added < this.liveMaxPasses) {
          // Predict the next pass now, conditioned on this pick, while the
          // player is still running the current one. The in-browser model
          // answers synchronously, so the track can always be extended
          // before the player reaches its end.
          this.livePendingToken = raw;
          this.computeNextCandidates(raw);
        } else {
          // Final pass: finish shortly after the sample gate.
          this.track.finish = g.s + this.track.diff.speed * 2.5;
          const lastIdx = this.track.sections.findIndex((s) => s.final);
          if (lastIdx >= 0) this.track.sections.splice(lastIdx, 1);
          this.track.sections.push({ stage: "loop", title: this.mode === "training" ? "Update" : this.mode === "quantize" ? "Ship" : "Append", pass: added, start: g.s + this.track.diff.speed * 0.5, end: g.s + this.track.diff.speed * 3.2, final: true });
        }
        this.setFace(label);
      }
    }

    if (ok) {
      this.addScore(g.kind === "sample" ? 250 : 100);
      this.raiseMult();
      this.squash = -0.3;
      this.fx(() => this.sound.correct());
      if (this.replaying) this.say(`Under the hood: pick “${label}” was the top token`, false);
      else if (this.mode === "training" && g.kind === "sample") this.say(`Loss down · ${this.loss.toFixed(2)}`, false);
    } else {
      const surpriseP = g.kind === "sample" ? (g.options[lane]?.weight ?? 0) : 0;
      const surprise = this.mode === "live" && g.kind === "sample" && surpriseP >= 0.15 && !this.replaying;
      if (surprise) this.addScore(150);
      this.say(
        this.replaying
          ? g.kind === "sample"
            ? `Under the hood: you picked “${label}” — top was “${right}”`
            : `Under the hood: you picked “${label}” — answer was “${right}”`
          : g.kind === "sample"
            ? this.mode === "training"
              ? `Loss up. Target was “${right}”`
              : this.mode === "quantize"
                ? `Drift added. Closest was “${right}”`
                : surprise
                  ? `Plausible invention (+150). “${right}” was top`
                  : `Unlikely token. “${right}” was the best pick`
            : `The answer was “${right}”`,
        true,
      );
      this.damage(false);
    }
  }

  private append(text: string) {
    this.context.unshift(text);
    this.context.length = Math.min(this.context.length, TAIL);
    this.context.forEach((c, i) => {
      this.tail[i].face.material = textMaterial(c, { w: 512, h: 288, size: 200 });
    });
    this.tail.forEach((t, i) => (t.pop = i === 0 ? 1 : 0.35));
  }

  private raiseMult() {
    this.mult = Math.min(MAX_MULT, this.mult + 1);
  }

  private addScore(base: number, label = "") {
    const pts = base * this.mult;
    this.score += pts;
    const text = label ? `${label} +${pts}` : `+${pts}`;
    this.popups.forEach((p) => this.scene.remove(p.mesh));
    this.popups = [];
    const mesh = new THREE.Mesh(PLANE, textMaterial(text, { w: 512, h: 128, size: 104 }));
    mesh.scale.set(3.2, 0.8, 1);
    // Beside the player, clear of the lane labels ahead.
    const side = (this.lane === 2 ? -1 : 1) * (this.portrait ? 1.8 : 2.6);
    mesh.position.set(this.x + side, this.y + 0.7, 0.7);
    mesh.renderOrder = 9;
    this.scene.add(mesh);
    this.popups.push({ mesh, life: 0.9, side });
  }

  private damage(slow: boolean) {
    this.mult = 1;
    this.shake = 1;
    this.invulnerable = slow ? 1.4 : 0.7;
    if (slow) this.slow = 0.5;
    if (this.phase === "demo" || this.phase === "replay") return;
    this.health--;
    this.fx(() => (slow ? this.sound.hit() : this.sound.wrong()));
    if (this.health <= 0) {
      this.sound.over();
      this.phase = "over";
      this.burst(this.x, this.y + 1, this.dist, 60, INK, 0.5);
    }
  }

  private finish() {
    if (this.phase === "demo" || this.phase === "replay") {
      this.demo();
      return;
    }
    this.bonus = this.health * 250 + (this.choices.right === this.choices.total ? 1000 : 0);
    this.score += this.bonus;
    this.phase = "clear";
    this.hint = null;
    this.toast = null;
    this.lane = 1;
    this.duck = 0;
    this.sound.clear();
    for (let i = 0; i < 3; i++) this.burst(laneX(i), 2.5, this.dist + 6, 40, PAPER, 0.4);
  }

  private say(text: string, bad: boolean) {
    this.toast = { id: ++this.toastId, text, bad };
    this.toastUntil = this.time + (bad ? 1.9 : 1.6);
  }

  /** Teaches each control the first two times it is needed on level one. */
  private updateHint() {
    if (this.phase !== "play" || this.levelIndex > 0) return;
    const next = this.track.solutions.find((o) => o.s > this.dist + 0.5);
    this.hint = null;
    if (!next || this.flight) return;
    const eta = (next.s - this.dist) / this.speed;
    const kind: Hint = next.move ?? (next.lane !== this.lane ? "lane" : null);
    if (!kind || eta > (kind === "lane" ? 1.9 : 1.15)) return;
    const n = this.hintsShown.get(kind) ?? 0;
    if (this.hintRow !== next.s) {
      if (n >= 3) return;
      this.hintRow = next.s;
      this.hintsShown.set(kind, n + 1);
    }
    this.hint = kind;
  }

  // ---------- Spawning ----------

  private remove(obj?: THREE.Object3D) {
    if (!obj) return;
    this.world.remove(obj);
    const i = this.live.findIndex((l) => l.obj === obj);
    if (i >= 0) this.live.splice(i, 1);
  }

  private spawn() {
    const t = this.track;
    const sp = this.spawned;
    const ahead = this.dist + VIEW + 10;

    while (sp.section < t.sections.length && t.sections[sp.section].start < ahead) {
      const sec = t.sections[sp.section++];
      const road = buildRoad(sec.stage, sec.start, sec.end);
      const sign = buildSign(sec.stage, sec.final ? "[end]" : sec.title, sec.start);
      this.world.add(road, sign);
      this.live.push({ s: sec.end, obj: road, dispose: road.userData.dispose }, { s: sec.start, obj: sign });
    }
    while (sp.chunkSection < t.sections.length && sp.chunkAt < ahead) {
      const sec = t.sections[sp.chunkSection];
      const len = Math.min(CHUNK, sec.end - sp.chunkAt);
      if (len > 2) {
        const g = buildChunk(sec.stage, sp.chunkAt, len, this.rng);
        this.world.add(g);
        this.live.push({ s: sp.chunkAt + len, obj: g, dispose: () => disposeChunk(g) });
      }
      sp.chunkAt += len;
      if (sp.chunkAt >= sec.end - 0.01) sp.chunkSection++;
    }
    while (sp.obstacle < t.obstacles.length && t.obstacles[sp.obstacle].s < ahead) this.spawnObstacle(t.obstacles[sp.obstacle++]);
    while (sp.pickup < t.pickups.length && t.pickups[sp.pickup].s < ahead) this.spawnPickup(t.pickups[sp.pickup++]);
    while (sp.gate < t.gates.length && t.gates[sp.gate].s < ahead) this.spawnGate(t.gates[sp.gate++]);

    for (let i = this.live.length - 1; i >= 0; i--) {
      const l = this.live[i];
      if (l.s < this.dist - 14) {
        this.world.remove(l.obj);
        l.dispose?.();
        this.live.splice(i, 1);
      }
    }
    const gone = this.dist - 14;
    for (const o of this.obstacleMeshes.keys()) if (o.s < gone) this.obstacleMeshes.delete(o);
    for (const o of this.pickupMeshes.keys()) if (o.s < gone) this.pickupMeshes.delete(o);
    for (const g of this.gateMeshes.keys()) if (g.s < gone) this.gateMeshes.delete(g);
  }

  private block(w: number, h: number, d: number, y: number, face: THREE.Material, side: THREE.Material) {
    const m = new THREE.Mesh(BOX, [side, side, side, side, face, side]);
    m.scale.set(w, h, d);
    m.position.y = y;
    m.castShadow = true;
    m.frustumCulled = false;
    m.renderOrder = 2;
    return m;
  }

  private spawnObstacle(o: Obstacle) {
    const g = new THREE.Group();
    const ink = solid(INK);
    const w = LANE - 0.12;
    if (o.kind === "wall") {
      const face = faceMaterial(o.label, { w: 256, h: 284, fg: PAPER, bg: INK, size: 120 });
      g.add(this.block(w - 0.15, 3.4, 1.3, 1.7, face, ink));
    } else if (o.kind === "low") {
      const face = faceMaterial(o.label, { w: 384, h: 116, fg: PAPER, bg: INK, size: 84 });
      g.add(this.block(w, 0.95, 0.8, 0.475, face, ink));
    } else {
      const face = faceMaterial(o.label, { w: 256, h: 256, fg: PAPER, bg: INK, size: 110 });
      g.add(this.block(w, 3.2, 0.8, 1.5 + 1.6, face, ink));
    }
    g.position.set(this.obstacleX(o), 0, -o.s);
    this.world.add(g);
    this.live.push({ s: o.s, obj: g });
    this.obstacleMeshes.set(o, g);
  }

  private spawnPickup(o: Pickup) {
    const g = new THREE.Group();
    const white = solid(PAPER);
    if (o.kind === "skip") {
      const face = faceMaterial("SKIP ↑", { w: 512, h: 512, size: 190 });
      const ramp = new THREE.Mesh(BOX, [white, white, face, white, white, white]);
      ramp.scale.set(2.9, 0.3, 3.4);
      ramp.position.y = 0.45;
      ramp.rotation.x = 0.24;
      ramp.castShadow = true;
      ramp.frustumCulled = false;
      g.add(ramp);
    } else {
      const face = faceMaterial(o.label, { w: 256, h: 192, size: 96 });
      const m = this.block(o.kind === "norm" ? 2 : 1.7, 1.2, 0.7, 1.15, face, white);
      g.add(m);
    }
    g.position.set(laneX(o.lane), 0, -o.s);
    this.world.add(g);
    this.live.push({ s: o.s, obj: g });
    this.pickupMeshes.set(o, g);
  }

  /** If the player sampled a different word, later questions refer to that word instead. */
  private gateLabels(g: Gate) {
    if (g.kind !== "attend") return g.options.map((o) => o.label);
    const prompt = this.track.level.tokens.map(show);
    return g.options.map((o) => {
      if (prompt.includes(o.label)) return o.label;
      return this.output.find((p) => p.expected === o.label)?.text ?? o.label;
    });
  }

  private spawnGate(gate: Gate) {
    const group = new THREE.Group();
    const white = solid(PAPER);
    const panels: THREE.Group[] = [];
    const bars: THREE.Mesh[] = [];
    const pcts: THREE.Mesh[] = [];
    this.gateLabels(gate).forEach((label, i) => {
      const p = new THREE.Group();
      const face = faceMaterial(label, { w: 512, h: 384, size: 250 });
      p.add(this.block(LANE - 0.22, 2.35, 0.3, 1.35, face, white));
      p.position.x = laneX(i);
      group.add(p);
      panels.push(p);
      if (gate.kind === "sample") {
        const bar = new THREE.Mesh(BAR, solid(STAGE_COLOR.sample.road));
        bar.position.set(laneX(i), 2.55, 0);
        bar.scale.set(2.3, 1, 0.3);
        bar.frustumCulled = false;
        const pct = new THREE.Mesh(PLANE, faceMaterial(`${Math.round(gate.options[i].weight * 100)}%`, { w: 256, h: 112, size: 92 }));
        pct.scale.set(2.3, 1, 1);
        pct.visible = this.levelIndex < 4;
        group.add(bar, pct);
        bars.push(bar);
        pcts.push(pct);
      }
    });
    group.position.z = -gate.s;
    this.world.add(group);
    this.live.push({ s: gate.s, obj: group });
    this.gateMeshes.set(gate, { group, panels, bars, pcts });
  }

  private burst(x: number, y: number, s: number, n: number, color: string, size: number) {
    const col = new THREE.Color(color);
    for (let i = 0; i < n; i++) {
      const k = this.bitCursor++ % this.particles.length;
      const p = this.particles[k];
      p.p.set(x + (Math.random() - 0.5) * 2.4, y + (Math.random() - 0.5) * 1.8, -s);
      p.v.set((Math.random() - 0.5) * 11, Math.random() * 9 + 1, -this.speed * (0.7 + Math.random() * 0.7));
      p.r.set(Math.random() * 6, Math.random() * 6, Math.random() * 6);
      p.size = size * (0.5 + Math.random());
      p.life = p.max = 0.5 + Math.random() * 0.5;
      this.bits.setColorAt(k, col);
    }
    if (this.bits.instanceColor) this.bits.instanceColor.needsUpdate = true;
  }

  // ---------- Drawing ----------

  private draw(dt: number) {
    const paused = this.phase === "pause";
    const step = paused ? 0 : dt;
    const t = this.time;
    this.world.position.z = this.dist;

    // Sky and fog drift to the current stage's hue.
    this.sky.lerp(this.tmpColor.set(STAGE_COLOR[this.section.stage].sky).lerp(this.modeTint, this.mode === "classic" ? 0 : 0.35), 1 - Math.exp(-step * 3));
    this.fog.color.copy(this.sky);
    bend.value.x = this.calm ? 0 : Math.sin(this.dist * 0.0052) * 0.0011;

    // Player pose
    const run = this.dist * 0.95;
    const ducking = this.duck > 0 && !this.flight;
    const airborne = this.y > 0.05;
    const dead = this.phase === "over";
    const squash = this.squash + (ducking ? 0.42 : 0);
    const bob = airborne || ducking ? 0 : Math.abs(Math.sin(run)) * 0.12;
    this.player.position.set(this.x, this.y, 0);
    this.player.scale.set(1 + squash * 0.35, Math.max(0.35, 1 - squash), 1 + squash * 0.2);
    const lean = (laneX(this.lane) - this.x) * 0.13;
    const tilt = this.flight ? -0.25 : airborne ? -this.vy * 0.014 : 0;
    this.player.rotation.set(dead ? -1.2 : tilt, -lean * 0.8, -lean);
    this.body.position.y = 0.98 + bob;
    this.face.position.y = 0.98 + bob;
    this.legs.forEach((leg, i) => {
      const a = run + i * Math.PI;
      leg.position.z = airborne ? 0.25 - i * 0.5 : Math.sin(a) * 0.4;
      leg.position.y = airborne ? 0.18 : 0.22 + Math.max(0, Math.cos(a)) * 0.22;
    });
    this.player.visible = this.invulnerable <= 0 || dead || this.phase === "clear" || Math.floor(t * 14) % 2 === 0;

    // Context tail follows the player's exact path.
    this.tail.forEach((tile, i) => {
      const on = i < this.context.length;
      tile.mesh.visible = on;
      if (!on) return;
      const back = 1.75 + i * 1.32;
      const at = this.path.find((p) => p.d <= this.dist - back) ?? this.path[this.path.length - 1];
      tile.pop *= Math.exp(-step * 7);
      if (at) tile.mesh.position.set(at.x, at.y * 0.85 + 0.22 + tile.pop * 0.25, back);
      tile.mesh.scale.setScalar(1 + tile.pop * 0.22);
    });

    // Orbs
    let n = 0;
    for (const o of this.track.orbs) {
      if (o.taken || o.s < this.dist - 6 || o.s > this.dist + VIEW || n >= 130) continue;
      this.m.makeTranslation(o.x, o.y + Math.sin(t * 4 + o.s) * 0.08, -o.s);
      this.orbs.setMatrixAt(n++, this.m);
    }
    this.orbs.count = n;
    this.orbs.instanceMatrix.needsUpdate = true;

    // Particles
    this.particles.forEach((p, i) => {
      p.life -= step;
      if (p.life > 0) {
        p.v.y -= 22 * step;
        p.p.addScaledVector(p.v, step);
        p.r.x += step * 7;
        p.r.z += step * 5;
        this.sc.setScalar(p.size * (p.life / p.max));
      } else this.sc.setScalar(0);
      this.q.setFromEuler(this.e.set(p.r.x, p.r.y, p.r.z));
      this.bits.setMatrixAt(i, this.m.compose(p.p, this.q, this.sc));
    });
    this.bits.instanceMatrix.needsUpdate = true;

    // Blocks drop away once passed, so they never hide the player from the camera.
    for (const [o, mesh] of this.obstacleMeshes) mesh.position.y = -Math.max(0, this.dist - 1.4 - o.s) * 1.5;
    for (const [g, mesh] of this.gateMeshes) mesh.group.position.y = -Math.max(0, this.dist - 1.4 - g.s) * 1.5;

    // Moving walls and floating pickups
    for (const [o, mesh] of this.obstacleMeshes) if (o.from !== undefined) mesh.position.x = this.obstacleX(o);
    for (const [o, mesh] of this.pickupMeshes) {
      if (o.kind === "skip") continue;
      mesh.position.y = Math.sin(t * 3 + o.s) * 0.12;
      mesh.rotation.y = Math.sin(t * 2 + o.s) * 0.25;
    }

    // Probability bars. Temperature makes them jitter.
    const temp = this.track.diff.temperature;
    for (const [g, mesh] of this.gateMeshes) {
      if (g.kind !== "sample") continue;
      mesh.bars.forEach((bar, i) => {
        const wobble = Math.sin(t * 5.5 + i * 2.1) * Math.sin(t * 3.1 + i * 4) * temp * 0.13;
        const h = Math.max(0.3, (g.options[i].weight + wobble) * 6.4);
        bar.scale.y = h;
        mesh.pcts[i].position.set(laneX(i), 2.55 + h + 0.5, 0.16);
      });
    }

    this.drawBeams();

    for (let i = this.popups.length - 1; i >= 0; i--) {
      const p = this.popups[i];
      p.life -= step;
      p.mesh.position.x = this.x + p.side;
      p.mesh.position.y += step * 0.9;
      const k = Math.min(1, p.life * 4);
      p.mesh.scale.set(3.2 * k, 0.8 * k, 1);
      if (p.life <= 0) {
        this.scene.remove(p.mesh);
        this.popups.splice(i, 1);
      }
    }

    // Camera
    const cam = this.camera;
    const follow = this.portrait ? 0.62 : 0.5;
    const lift = this.y * (this.flight ? 0.75 : 0.28);
    const fov = this.portrait ? 66 : 46;
    const targetFov = fov + (this.flight ? 9 : 0);
    if (Math.abs(cam.fov - targetFov) > 0.05) {
      cam.fov += (targetFov - cam.fov) * (1 - Math.exp(-dt * 6));
      cam.updateProjectionMatrix();
    }
    const jolt = this.calm ? 0 : this.shake * this.shake * 0.45;
    cam.position.set(
      this.x * follow + Math.sin(t * 61) * jolt,
      (this.portrait ? 8.2 : 6.1) + lift + Math.cos(t * 53) * jolt,
      this.portrait ? 12.5 : 11.5,
    );
    cam.up.set(0, 1, 0);
    cam.lookAt(this.x * follow * 0.9, (this.portrait ? 1.2 : 1.9) + lift * 0.8, -11);
    if (this.section.stage === "loop" && !this.section.final && !this.calm) {
      const u = (this.dist - this.section.start) / (this.section.end - this.section.start);
      const k = Math.max(0, Math.min(1, (u - 0.12) / 0.76));
      cam.rotateZ(Math.PI * 2 * k * k * (3 - 2 * k));
    }
    this.renderer.render(this.scene, cam);
  }

  private drawBeams() {
    const g = this.nextGate();
    const show = g && g.kind === "attend" && this.section.stage === "attend" && g.s - this.dist < 70;
    this.beams.forEach((beam, i) => {
      beam.visible = !!show;
      if (!g || !show) return;
      const pos = beam.geometry.getAttribute("position") as THREE.BufferAttribute;
      const n = pos.count / 2;
      const dz = g.s - this.dist;
      const width = 0.05 + g.options[i].weight * 0.75;
      const x1 = laneX(i);
      for (let k = 0; k < n; k++) {
        const u = k / (n - 1);
        const x = this.x + (x1 - this.x) * u;
        const y = this.y + 1.9 + 4 * u * (1 - u) * Math.min(4.2, dz * 0.11) + u * 1.1;
        const w = width * (0.35 + 0.65 * u);
        pos.setXYZ(k * 2, x - w / 2, y, -dz * u);
        pos.setXYZ(k * 2 + 1, x + w / 2, y, -dz * u);
      }
      pos.needsUpdate = true;
    });
  }

  private nextGate() {
    return this.track.gates.find((g) => g.picked === null);
  }

  // ---------- HUD ----------

  private objective(gate?: Gate) {
    // No output token yet means we are still in prefill: the prompt is being
    // processed (in parallel, all at once in a real model). After the first
    // sample we are decoding: one new token per pass, with the past served
    // from the KV cache. The game replays the stages either way — the labels
    // say which real phase each stretch stands for.
    const decode = this.output.length > 0;
    if (this.mode === "training") {
      switch (this.section.stage) {
        case "tokenize":
          return gate ? "Token ids · Which piece comes next?" : "Batch example · tokenize it";
        case "embed":
          return "Embed + position · ride the wave — position is order";
        case "attend":
          return gate?.kind === "attend" ? gate.ask : "Attention · Q·K scores → softmax → ×V";
        case "transform":
          return "Feed-forward + norm · take +, dodge −";
        case "sample":
          return gate?.kind === "sample" ? gate.ask : "Output head · loss vs target";
        case "loop":
          return this.section.final ? "Weights updated · step done" : "Backward + update · gradients flow, weights move";
      }
    }
    if (this.mode === "quantize") {
      const bits = this.levelIndex === 0 ? "8-bit" : "4-bit";
      switch (this.section.stage) {
        case "tokenize":
          return gate ? "Trained weights · Which piece comes next?" : "Load the FP32 weights";
        case "embed":
          return "Rounding grid · ride the wave to the nearest step";
        case "attend":
          return gate?.kind === "attend" ? gate.ask : "Clip outliers into the range";
        case "transform":
          return `Store as ${bits} · take +, dodge overflow −`;
        case "sample":
          return gate?.kind === "sample" ? gate.ask : "Quality check · output vs original";
        case "loop":
          return this.section.final ? "Model shipped" : "Next chunk · scale locked";
      }
    }
    switch (this.section.stage) {
      case "tokenize":
        return gate ? "Which piece comes next?" : "Prefill · Tokenize the prompt";
      case "embed":
        return decode ? "Decode · Embed the new token — ride the wave" : "Prefill · Embed every prompt token — ride the wave";
      case "attend":
        return gate?.kind === "attend" ? gate.ask : decode ? "Decode · Attend over the cached past" : "Prefill · Tokens attend to earlier tokens";
      case "transform":
        return decode ? "Decode · Transform the new token: take +, dodge −" : "Prefill · Transform all tokens: take +, dodge −";
      case "sample":
        return gate?.kind === "sample" ? "Pick the most likely token (greedy decoding)" : "Token sampled — it joins the input";
      case "loop": {
        const last = this.output[this.output.length - 1]?.text ?? "";
        return this.section.final ? "End of sequence" : `“${last}” joins the input. Real models cache the past and process only it`;
      }
    }
  }

  private publish() {
    const gate = this.nextGate();
    const inSection = gate && gate.s < this.section.end;
    const close = inSection && (gate.s - this.dist) / Math.max(6, this.track.diff.speed) < 3.2;
    const passCount = this.mode === "live" || this.mode === "training" || this.mode === "quantize" ? this.liveMaxPasses : this.track.level.output.length;
    const currentPass = this.mode === "live" ? this.output.length : Math.min(this.section.pass, this.track.level.output.length - 1);
    const showPercent = this.mode === "live" || this.mode === "quantize" || this.cacheReveals > 0;
    if (this.cacheReveals > 0 && gate) {
      this.gateMeshes.get(gate)?.pcts.forEach((p) => (p.visible = true));
    }
    const snap: Snapshot = {
      phase: this.phase,
      mode: this.mode,
      levelIndex: this.levelIndex,
      score: this.score,
      mult: this.mult,
      health: this.health,
      stage: this.section.stage,
      pass: currentPass,
      passes: passCount,
      ask: this.objective(inSection ? gate : undefined),
      tokens: this.track.level.tokens,
      tokenized: this.tokenized,
      output: this.output,
      gate: close
        ? {
            id: gate.s,
            labels: this.gateLabels(gate),
            pct: gate.kind === "sample" && showPercent ? gate.options.map((o) => Math.max(1, Math.round(o.weight * 100))) : null,
          }
        : null,
      lane: this.lane,
      dims: this.section.dims ? { got: this.dimsGot, total: this.section.dims } : null,
      toast: this.toast,
      hint: this.hint,
      choices: this.choices,
      bonus: this.bonus,
      liveInfo:
        (this.mode === "live" || this.mode === "training" || this.mode === "quantize") && !this.replaying
          ? this.mode === "training"
            ? `training simulation · ${this.liveStrategy} sampling · ${this.liveMs} ms`
            : this.mode === "quantize"
              ? `quantization simulation · ${this.liveStrategy} sampling · ${this.liveMs} ms`
              : `in-browser 4-gram model · ${this.liveStrategy} sampling · predicted in ${this.liveMs} ms`
          : null,
      liveMs: (this.mode === "live" || this.mode === "training" || this.mode === "quantize") && !this.replaying ? this.liveMs : 0,
      cache: this.cacheReveals,
      loss: this.mode === "training" ? this.loss : 0,
      qerror: this.mode === "quantize" && this.qErrCount ? this.qErrSum / this.qErrCount : 0,
      recording: this.phase === "demo" ? null : this.recording,
      replayInfo: this.replaying
        ? `REPLAY · ${this.mode === "live" ? "Live" : this.mode === "training" ? "Training" : this.mode === "quantize" ? "Quantize" : "Classic"} level ${this.levelIndex + 1} · gate ${this.replayResolved} of ${this.track.gates.length}`
        : null,
    };
    const json = JSON.stringify(snap);
    if (json === this.lastJson) return;
    this.lastJson = json;
    this.emit(JSON.parse(json) as Snapshot);
  }
}
