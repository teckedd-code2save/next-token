/**
 * GET  /api/leaderboard?mode=live&level=all|3&limit=25
 *        → { configured, mode, level, entries: [{name, score, levelIndex,
 *           right, total, date, runId}] }  (score desc, earliest first)
 * POST /api/leaderboard   { name, score, mode, levelIndex, right, total,
 *                           date, runId }
 *        → { ok, duplicate, rank }  (rank is 1-based on the all-mode board)
 *
 * Scores are public by design — that is the point of a leaderboard. No
 * accounts, emails or personal data are involved: a player-chosen display
 * name plus the run's numbers. (Owner-only operational analytics live
 * separately in Vercel Analytics and never touch this endpoint.)
 *
 * Until the owner sets UPSTASH_REDIS_REST_URL / UPSTASH_REDIS_REST_TOKEN in
 * Vercel, both verbs answer `configured: false` (GET 503 with an empty
 * board) and the game falls back to its on-device best runs.
 */
import { boardKey, clampLimit, getStorage, pipeline, validateEntry } from "./_lb.mjs";

const RUN_TTL_SECONDS = 30 * 24 * 3600;
const RATE_LIMIT_PER_MINUTE = 30;
const KEEP_PER_BOARD = 1000;

async function readBody(req) {
  if (req.body && typeof req.body === "object") return req.body;
  if (typeof req.body === "string" && req.body) {
    try {
      return JSON.parse(req.body);
    } catch {
      return null;
    }
  }
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  try {
    return JSON.parse(Buffer.concat(chunks).toString("utf8"));
  } catch {
    return null;
  }
}

function clientIp(req) {
  const forwarded = req.headers?.["x-forwarded-for"];
  if (typeof forwarded === "string" && forwarded.trim()) return forwarded.split(",")[0].trim().slice(0, 64);
  return req.socket?.remoteAddress?.slice(0, 64) || "unknown";
}

async function handleGet(req, res, storage) {
  if (!storage) return res.status(503).json({ configured: false, entries: [] });
  const qm = req.query?.mode;
  const mode = qm === "classic" || qm === "training" || qm === "quantize" ? qm : "live";
  const rawLevel = req.query?.level;
  const level =
    rawLevel === undefined || rawLevel === "all" ? null : Number.parseInt(String(rawLevel), 10);
  const safeLevel = level === null || !Number.isInteger(level) || level < 0 || level > 60 ? null : level;
  const limit = clampLimit(req.query?.limit, 25, 50);

  const [flat] = await pipeline(storage, [["ZREVRANGE", boardKey(mode, safeLevel), 0, limit - 1, "WITHSCORES"]]);
  const rows = Array.isArray(flat) ? flat : [];
  const entries = [];
  for (let i = 0; i + 1 < rows.length + 1 && i < rows.length; i += 2) {
    try {
      const parsed = JSON.parse(rows[i]);
      if (parsed && typeof parsed.name === "string" && typeof parsed.score === "number") {
        entries.push({
          name: parsed.name,
          score: parsed.score,
          mode: parsed.mode === "classic" || parsed.mode === "training" || parsed.mode === "quantize" ? parsed.mode : "live",
          levelIndex: Number.isInteger(parsed.levelIndex) ? parsed.levelIndex : 0,
          right: Number.isInteger(parsed.right) ? parsed.right : 0,
          total: Number.isInteger(parsed.total) ? parsed.total : 0,
          date: typeof parsed.date === "number" ? parsed.date : 0,
          runId: typeof parsed.runId === "string" ? parsed.runId : "",
        });
      }
    } catch {
      // Skip a malformed member rather than failing the whole board.
    }
  }
  entries.sort((a, b) => b.score - a.score || a.date - b.date);
  res.setHeader("Cache-Control", "public, s-maxage=15, stale-while-revalidate=60");
  return res.status(200).json({ configured: true, mode, level: safeLevel, entries });
}

async function handlePost(req, res, storage) {
  if (!storage) return res.status(503).json({ configured: false, ok: false });
  const body = await readBody(req);
  const { entry, error } = validateEntry(body);
  if (error || !entry) return res.status(400).json({ configured: true, ok: false, error: error || "bad_body" });

  // Gentle per-IP rate limit: plenty for humans, useless for spam floods.
  const rlKey = `rlm:${clientIp(req)}`;
  const [count] = await pipeline(storage, [["INCR", rlKey]]);
  if (count === 1) await pipeline(storage, [["EXPIRE", rlKey, 60]]);
  if (typeof count === "number" && count > RATE_LIMIT_PER_MINUTE) {
    return res.status(429).json({ configured: true, ok: false, error: "rate_limited" });
  }

  const member = JSON.stringify(entry);
  const allKey = boardKey(entry.mode, null);
  const levelKey = boardKey(entry.mode, entry.levelIndex);

  // Claim this runId exactly once; a repeat publish is a no-op success.
  const [claimed] = await pipeline(storage, [["SET", `run:${entry.runId}`, "1", "NX", "EX", String(RUN_TTL_SECONDS)]]);
  if (claimed === null) {
    const [rank0] = await pipeline(storage, [["ZREVRANK", allKey, member]]);
    return res.status(200).json({
      configured: true,
      ok: true,
      duplicate: true,
      rank: typeof rank0 === "number" && rank0 >= 0 ? rank0 + 1 : null,
    });
  }

  const results = await pipeline(storage, [
    ["ZADD", allKey, String(entry.score), member],
    ["ZADD", levelKey, String(entry.score), member],
    ["ZREMRANGEBYRANK", allKey, "0", String(-KEEP_PER_BOARD - 1)],
    ["ZREMRANGEBYRANK", levelKey, "0", String(-KEEP_PER_BOARD - 1)],
    ["ZREVRANK", allKey, member],
  ]);
  const rank0 = results[4];
  return res.status(200).json({
    configured: true,
    ok: true,
    duplicate: false,
    rank: typeof rank0 === "number" && rank0 >= 0 ? rank0 + 1 : null,
  });
}

export default async function handler(req, res) {
  res.setHeader("Content-Type", "application/json");
  try {
    const storage = getStorage();
    if (req.method === "GET" || req.method === "HEAD") return await handleGet(req, res, storage);
    if (req.method === "POST") return await handlePost(req, res, storage);
    return res.status(405).json({ configured: !!storage, ok: false, error: "method_not_allowed" });
  } catch (err) {
    console.error("leaderboard api error", err);
    return res.status(500).json({ ok: false, error: "server_error" });
  }
}
