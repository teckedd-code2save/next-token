import type { Stage } from "./levels";

export const INK = "#17130f";
export const PAPER = "#ffffff";

/**
 * Each stage is one flat hue. Black always hurts and white always helps,
 * so the rules stay readable while the world changes color.
 */
export const STAGE_COLOR: Record<Stage, { sky: string; road: string; prop: string; propAlt: string }> = {
  tokenize: { sky: "#f7bd3f", road: "#e39a1c", prop: "#f0aa28", propAlt: "#ffd573" },
  embed: { sky: "#5cc9a7", road: "#33a683", prop: "#45b894", propAlt: "#93e2c8" },
  attend: { sky: "#f5795a", road: "#d9573a", prop: "#e8684a", propAlt: "#ffa88f" },
  transform: { sky: "#7fb2f7", road: "#568fdd", prop: "#689fea", propAlt: "#b3d2ff" },
  sample: { sky: "#f3a5c7", road: "#d97ea8", prop: "#e690b7", propAlt: "#ffd0e3" },
  loop: { sky: "#c9b6f5", road: "#a48be0", prop: "#b5a0eb", propAlt: "#e4daff" },
};

export const STAGES: { id: Stage; label: string }[] = [
  { id: "tokenize", label: "Tokenize" },
  { id: "embed", label: "Embed" },
  { id: "attend", label: "Attend" },
  { id: "transform", label: "Transform" },
  { id: "sample", label: "Sample" },
];
