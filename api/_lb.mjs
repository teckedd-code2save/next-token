/**
 * Shared-leaderboard backend helpers (Vercel serverless function side).
 *
 * Storage is Redis sorted sets accessed over the Upstash REST API with plain
 * `fetch` — no SDK dependency. Two boards per mode are maintained:
 *   lb:v1:{mode}:all        — every published run in that mode
 *   lb:v1:{mode}:{level}    — runs finished on that level
 * plus a `run:{runId}` key (NX, 30-day TTL) so re-publishing the same run —
 * retry taps, double effects, flaky networks — can never double-post.
 *
 * Configuration is read per-request from server-side environment variables
 * (UPSTASH_REDIS_REST_URL / UPSTASH_REDIS_REST_TOKEN, or the Vercel KV
 * aliases KV_REST_API_URL / KV_REST_API_TOKEN). The keys never leave the
 * server. When they are not set the API reports `configured: false` and the
 * game falls back to its on-device best-runs board.
 */

export function getStorage() {
  const url = process.env.UPSTASH_REDIS_REST_URL || process.env.KV_REST_API_URL || "";
  const token = process.env.UPSTASH_REDIS_REST_TOKEN || process.env.KV_REST_API_TOKEN || "";
  if (!url || !token) return null;
  return { url: url.replace(/\/+$/, ""), token };
}

/** Run a pipeline of Redis commands; resolves to the array of results. */
export async function pipeline(storage, commands) {
  const res = await fetch(`${storage.url}/pipeline`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${storage.token}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(commands),
  });
  if (!res.ok) throw new Error(`redis pipeline failed: HTTP ${res.status}`);
  const data = await res.json();
  return (Array.isArray(data) ? data : []).map((item) => item?.result ?? null);
}

export function boardKey(mode, level) {
  return level === null || level === undefined ? `lb:v1:${mode}:all` : `lb:v1:${mode}:${level}`;
}

export function clampLimit(value, fallback = 25, max = 50) {
  const n = Number.parseInt(String(value ?? ""), 10);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(1, n));
}

const NAME_RE = /^[\p{L}\p{N}][\p{L}\p{N} _.'-]*$/u;
const RUN_ID_RE = /^[A-Za-z0-9-]{8,64}$/;
// Minimal blocklist: enough to keep the public board presentable without
// pretending to be a moderation system (which would be its own project).
const BLOCKED = ["shit", "fuck", "bitch", "asshole", "bastard", "whore", "nigger", "faggot"];

export const MAX_SCORE = 2_000_000;

/**
 * Validate and normalize a submitted run. Returns { entry } or { error }.
 * Dates are clamped to plausible values rather than rejected, so a client
 * with a skewed clock still publishes with a sane timestamp.
 */
export function validateEntry(raw, now = Date.now()) {
  if (!raw || typeof raw !== "object") return { error: "bad_body" };

  const name = typeof raw.name === "string" ? raw.name.trim().replace(/\s+/g, " ").slice(0, 20) : "";
  if (name.length < 2 || name.length > 20 || !NAME_RE.test(name)) return { error: "bad_name" };
  const lowered = name.toLowerCase();
  if (BLOCKED.some((w) => lowered.includes(w))) return { error: "name_not_allowed" };

  const score = Number(raw.score);
  if (!Number.isInteger(score) || score < 0 || score > MAX_SCORE) return { error: "bad_score" };

  const mode = raw.mode === "classic" || raw.mode === "live" || raw.mode === "training" || raw.mode === "quantize" ? raw.mode : null;
  if (!mode) return { error: "bad_mode" };

  const levelIndex = Number(raw.levelIndex);
  if (!Number.isInteger(levelIndex) || levelIndex < 0 || levelIndex > 60) return { error: "bad_level" };

  const total = Number(raw.total);
  const right = Number(raw.right);
  if (!Number.isInteger(total) || !Number.isInteger(right) || total < 0 || total > 400 || right < 0 || right > total) {
    return { error: "bad_gates" };
  }

  const runId = typeof raw.runId === "string" ? raw.runId : "";
  if (!RUN_ID_RE.test(runId)) return { error: "bad_run_id" };

  let date = Number(raw.date);
  if (!Number.isFinite(date)) date = now;
  date = Math.min(now + 60_000, Math.max(now - 30 * 24 * 3600 * 1000, Math.floor(date)));

  return { entry: { name, score, mode, levelIndex, right, total, date, runId } };
}
