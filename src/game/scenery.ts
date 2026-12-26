import * as THREE from "three";
import type { Stage } from "./levels";
import { faceMaterial, solid } from "./materials";
import { INK, STAGE_COLOR } from "./palette";
import { LANE } from "./track";

export const CHUNK = 40;

const BOX = new THREE.BoxGeometry(1, 1, 1);
const PILLAR = new THREE.BoxGeometry(1, 1, 1).translate(0, -0.5, 0);
const BALL = new THREE.SphereGeometry(1, 16, 12);
const ROD = new THREE.CylinderGeometry(0.07, 0.07, 1, 5);
const ARC = new THREE.TorusGeometry(1, 0.026, 6, 28, Math.PI);
const RING = new THREE.TorusGeometry(9, 0.42, 8, 44);

const m4 = new THREE.Matrix4();
const q = new THREE.Quaternion();
const e = new THREE.Euler();
const p = new THREE.Vector3();
const sc = new THREE.Vector3();
const UP = new THREE.Vector3(0, 1, 0);

type Place = { x: number; y: number; z: number; sx: number; sy: number; sz: number; rx?: number; ry?: number; rz?: number };

function instances(geo: THREE.BufferGeometry, mat: THREE.Material, places: Place[]) {
  const mesh = new THREE.InstancedMesh(geo, mat, Math.max(1, places.length));
  mesh.count = places.length;
  places.forEach((o, i) => {
    q.setFromEuler(e.set(o.rx ?? 0, o.ry ?? 0, o.rz ?? 0));
    mesh.setMatrixAt(i, m4.compose(p.set(o.x, o.y, o.z), q, sc.set(o.sx, o.sy, o.sz)));
  });
  mesh.frustumCulled = false;
  return mesh;
}

/** Oversized type blocks, some split where a tokenizer would cut them. */
function tokenize(g: THREE.Group, rng: () => number, len: number) {
  const c = STAGE_COLOR.tokenize;
  const letters = "AEGKMRSTWabegkmrstz&?#";
  for (let z = 5; z < len; z += 9) {
    for (const side of [-1, 1]) {
      const size = 5 + rng() * 5;
      const x = side * (10 + size / 2 + rng() * 7);
      const y = -3 + rng() * 5;
      const alt = rng() < 0.5;
      const bg = alt ? c.propAlt : c.prop;
      const face = faceMaterial(letters[Math.floor(rng() * letters.length)], { w: 256, h: 256, fg: c.road, bg, size: 230, stretch: "expanded" });
      const plain = solid(bg);
      const block = new THREE.Mesh(BOX, [side < 0 ? face : plain, side > 0 ? face : plain, plain, plain, face, plain]);
      block.scale.setScalar(size);
      block.position.set(x, y, -z - rng() * 4);
      block.rotation.set((rng() - 0.5) * 0.3, side * (0.1 + rng() * 0.35), (rng() - 0.5) * 0.35);
      block.frustumCulled = false;
      g.add(block);
      if (rng() < 0.55) {
        const slab = new THREE.Mesh(BOX, solid(alt ? c.prop : c.propAlt));
        slab.scale.set(size * 0.95, size * 0.28, size * 0.95);
        slab.position.set(x + side * 0.7, y + size * 0.78, block.position.z);
        slab.rotation.copy(block.rotation);
        slab.frustumCulled = false;
        g.add(slab);
      }
    }
  }
}

/** A field of columns whose heights form a smooth surface, like values in a vector space. */
function embed(g: THREE.Group, _rng: () => number, len: number, start: number) {
  const c = STAGE_COLOR.embed;
  const a: Place[] = [];
  const b: Place[] = [];
  let k = 0;
  for (let z = 1.3; z < len; z += 2.6) {
    for (const side of [-1, 1]) {
      for (let i = 0; i < 11; i++) {
        const x = side * (8 + i * 2.6);
        const s = start + z;
        const h = Math.sin(s * 0.11 + i * 0.5 * side) * 2.2 + Math.sin(s * 0.043 - i * 0.32) * 2.4 + i * 0.32 - 2.4;
        (k++ % 5 === 0 ? b : a).push({ x, y: h, z: -z, sx: 2.1, sy: 26, sz: 2.1 });
      }
    }
  }
  g.add(instances(PILLAR, solid(c.prop), a), instances(PILLAR, solid(c.propAlt), b));
}

/** Rows of token slabs joined by arcs, the usual picture of attention weights. */
function attend(g: THREE.Group, rng: () => number, len: number) {
  const c = STAGE_COLOR.attend;
  const slabs: Place[] = [];
  const arcs: Place[] = [];
  const bold: Place[] = [];
  for (const side of [-1, 1]) {
    for (let col = 0; col < 3; col++) {
      const x = side * (9.5 + col * 8);
      const base = -1.5 + col * 1.4;
      for (let z = 2; z < len; z += 5) slabs.push({ x, y: base, z: -z, sx: 3.4, sy: 1.1, sz: 3.6 });
      for (let n = 0; n < 5; n++) {
        const span = 5 * (1 + Math.floor(rng() * 4));
        const from = 2 + 5 * Math.floor(rng() * (len / 5));
        const r = span / 2;
        (rng() < 0.3 ? bold : arcs).push({ x, y: base + 0.5, z: -from - r, sx: r, sy: r * 1.25, sz: r * 1.6, ry: Math.PI / 2 });
      }
    }
  }
  for (let z = 10; z < len; z += 20) {
    arcs.push({ x: 0, y: -1.2, z: -z, sx: 9.5, sy: 9 + rng() * 4, sz: 11, ry: (rng() - 0.5) * 0.5 });
  }
  g.add(instances(BOX, solid(c.prop), slabs), instances(ARC, solid(c.propAlt), arcs), instances(ARC, solid("#ffd9cd"), bold));
}

/** Fully connected layers on both sides of the road. */
function transform(g: THREE.Group, rng: () => number, len: number) {
  const c = STAGE_COLOR.transform;
  const nodes: Place[] = [];
  const lit: Place[] = [];
  const step = 10;
  const layers: THREE.Vector3[][][] = [[], []];
  for (let z = 0; z <= len; z += step) {
    [-1, 1].forEach((side, si) => {
      const layer: THREE.Vector3[] = [];
      for (let i = 0; i < 6; i++) {
        const v = new THREE.Vector3(side * (10 + (i % 2) * 7), -3 + Math.floor(i / 2) * 5 + (i % 2) * 1.5, -z);
        layer.push(v);
        if (z < len) (rng() < 0.3 ? lit : nodes).push({ x: v.x, y: v.y, z: v.z, sx: 1.05, sy: 1.05, sz: 1.05 });
      }
      layers[si].push(layer);
    });
  }
  const rods = new THREE.InstancedMesh(ROD, solid(c.propAlt), layers[0].length * 2 * 36);
  let n = 0;
  const dir = new THREE.Vector3();
  for (const side of layers) {
    for (let l = 0; l < side.length - 1; l++) {
      for (const a of side[l]) {
        for (const b of side[l + 1]) {
          if (rng() < 0.45) continue;
          dir.subVectors(b, a);
          const d = dir.length();
          q.setFromUnitVectors(UP, dir.normalize());
          rods.setMatrixAt(n++, m4.compose(p.addVectors(a, b).multiplyScalar(0.5), q, sc.set(1, d, 1)));
        }
      }
    }
  }
  rods.count = n;
  rods.frustumCulled = false;
  g.add(instances(BALL, solid(c.road), nodes), instances(BALL, solid(c.propAlt), lit), rods);
}

/** Probability distributions as a skyline: one spike, long tail. */
function sample(g: THREE.Group, rng: () => number, len: number) {
  const c = STAGE_COLOR.sample;
  const a: Place[] = [];
  const b: Place[] = [];
  for (let z = 2; z < len; z += 4) {
    for (const side of [-1, 1]) {
      const peak = Math.floor(rng() * 7);
      for (let i = 0; i < 8; i++) {
        const h = 1 + 13 * Math.exp(-Math.abs(i - peak) * 0.9) * (0.5 + rng() * 0.6) + i * 0.7;
        const o = { x: side * (8.5 + i * 3), y: h - 5, z: -z, sx: 2.5, sy: h + 22, sz: 2.8 };
        (i === peak ? b : a).push(o);
      }
    }
  }
  g.add(instances(PILLAR, solid(c.prop), a), instances(PILLAR, solid(c.propAlt), b));
}

/** The way back to the start of the network. */
function loop(g: THREE.Group, _rng: () => number, len: number) {
  const c = STAGE_COLOR.loop;
  const a: Place[] = [];
  const b: Place[] = [];
  let k = 0;
  for (let z = 3; z < len; z += 7) (k++ % 2 ? b : a).push({ x: 0, y: 2, z: -z, sx: 1, sy: 1, sz: 1 });
  g.add(instances(RING, solid(c.propAlt), a), instances(RING, solid(c.road), b));
}

const BUILD = { tokenize, embed, attend, transform, sample, loop };

export function buildChunk(stage: Stage, start: number, len: number, rng: () => number) {
  const g = new THREE.Group();
  BUILD[stage](g, rng, len, start);
  g.position.z = -start;
  return g;
}

export function disposeChunk(g: THREE.Group) {
  g.traverse((o) => {
    if (o instanceof THREE.InstancedMesh) o.dispose();
  });
}

/** One stretch of road in the color of its stage, plus lane marks. */
export function buildRoad(stage: Stage, start: number, end: number) {
  const c = STAGE_COLOR[stage];
  const len = end - start;
  const g = new THREE.Group();
  const width = LANE * 3 + 0.5;
  const geo = new THREE.BoxGeometry(width, 0.7, len, 1, 1, Math.max(2, Math.ceil(len / 3)));
  const road = new THREE.Mesh(geo, solid(c.road));
  road.position.set(0, -0.35, -len / 2);
  road.receiveShadow = true;
  road.frustumCulled = false;
  g.add(road);
  const marks: Place[] = [];
  const edges: Place[] = [];
  for (let z = 1.5; z < len; z += 4) {
    for (const x of [-LANE / 2, LANE / 2]) marks.push({ x, y: 0.01, z: -z, sx: 0.13, sy: 0.02, sz: 1.7 });
    for (const x of [-width / 2, width / 2]) edges.push({ x, y: 0.05, z: -z, sx: 0.28, sy: 0.35, sz: 4.02 });
  }
  g.add(instances(BOX, solid(c.sky), marks), instances(BOX, solid(c.propAlt), edges));
  g.position.z = -start;
  g.userData.dispose = () => geo.dispose();
  return g;
}

/** Overhead sign at the start of each stage. */
export function buildSign(stage: Stage, title: string, at: number) {
  const c = STAGE_COLOR[stage];
  const g = new THREE.Group();
  const post = solid(c.road);
  for (const x of [-6.1, 6.1]) {
    const m = new THREE.Mesh(BOX, post);
    m.scale.set(0.7, 12.4, 0.7);
    m.position.set(x, 1.2, 0);
    m.frustumCulled = false;
    g.add(m);
  }
  const face = faceMaterial(title, { w: 1024, h: 200, fg: INK, bg: c.propAlt, size: 170, stretch: "expanded" });
  const beam = new THREE.Mesh(BOX, [post, post, post, post, face, post]);
  beam.scale.set(12.9, 2.5, 0.8);
  beam.position.set(0, 8.6, 0.1);
  beam.frustumCulled = false;
  g.add(beam);
  g.position.z = -at;
  return g;
}
