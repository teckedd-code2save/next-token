import * as THREE from "three";
import { INK, PAPER } from "./palette";

/** Shared by every material: how far the world curls away from the camera. */
export const bend = { value: new THREE.Vector2(0, -0.0016) };

/** Patches a material so distant geometry curves with the horizon. */
export function curved<T extends THREE.Material>(mat: T): T {
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uBend = bend;
    shader.vertexShader =
      "uniform vec2 uBend;\n" +
      shader.vertexShader.replace(
        "#include <project_vertex>",
        `#include <project_vertex>
        float bendZ = max(0.0, -mvPosition.z - 14.0);
        mvPosition.xy += uBend * bendZ * bendZ;
        gl_Position = projectionMatrix * mvPosition;`,
      );
  };
  mat.customProgramCacheKey = () => "curved";
  return mat;
}

const lambertCache = new Map<string, THREE.MeshLambertMaterial>();
export function solid(color: string) {
  let m = lambertCache.get(color);
  if (!m) {
    m = curved(new THREE.MeshLambertMaterial({ color }));
    lambertCache.set(color, m);
  }
  return m;
}

export const FONT = '"Archivo Variable", "Arial Narrow", Arial, sans-serif';

interface LabelOptions {
  w: number;
  h: number;
  fg?: string;
  /** Omit for a transparent background. */
  bg?: string;
  size?: number;
  stretch?: "extra-condensed" | "condensed" | "normal" | "expanded";
}

const textureCache = new Map<string, THREE.CanvasTexture>();

/** Draws text onto a texture, shrinking it to fit. */
export function labelTexture(text: string, o: LabelOptions) {
  const key = `${text}|${o.w}|${o.h}|${o.fg}|${o.bg}|${o.size}|${o.stretch}`;
  const hit = textureCache.get(key);
  if (hit) return hit;
  const c = document.createElement("canvas");
  c.width = o.w;
  c.height = o.h;
  const g = c.getContext("2d")!;
  if (o.bg) {
    g.fillStyle = o.bg;
    g.fillRect(0, 0, o.w, o.h);
  }
  let size = o.size ?? o.h * 0.72;
  const font = (px: number) => `800 ${o.stretch ?? "condensed"} ${px}px ${FONT}`;
  g.font = font(size);
  const max = o.w * 0.88;
  const width = g.measureText(text).width;
  if (width > max) size *= max / width;
  g.font = font(size);
  g.fillStyle = o.fg ?? INK;
  g.textAlign = "center";
  g.textBaseline = "alphabetic";
  const m = g.measureText("Hx");
  g.fillText(text, o.w / 2, o.h / 2 + (m.actualBoundingBoxAscent - m.actualBoundingBoxDescent) / 2);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  textureCache.set(key, t);
  return t;
}

const labelMats = new Map<string, THREE.MeshLambertMaterial | THREE.MeshBasicMaterial>();

/** Painted face for a solid block. */
export function faceMaterial(text: string, o: LabelOptions) {
  const key = `f|${text}|${o.w}|${o.h}|${o.fg}|${o.bg}|${o.size}|${o.stretch}`;
  let m = labelMats.get(key);
  if (!m) {
    m = curved(new THREE.MeshLambertMaterial({ map: labelTexture(text, { bg: PAPER, ...o }) }));
    labelMats.set(key, m);
  }
  return m;
}

/** Text with no background. */
export function textMaterial(text: string, o: LabelOptions) {
  const key = `t|${text}|${o.w}|${o.h}|${o.fg}|${o.size}|${o.stretch}`;
  let m = labelMats.get(key);
  if (!m) {
    m = curved(new THREE.MeshBasicMaterial({ map: labelTexture(text, o), transparent: true, depthWrite: false }));
    labelMats.set(key, m);
  }
  return m;
}
