import { localModel, tokenize } from "./_model.mjs";


export const config = { runtime: "nodejs", maxDuration: 10 };

const MS = 7_000;

function clean(t) {
  if (!t) return ".";
  return t;
}

async function callOpenAI(joined) {
  const key = process.env.OPENAI_API_KEY;
  if (!key) return null;
  const base = process.env.OPENAI_BASE_URL || "https://api.openai.com/v1";
  const modelName = process.env.OPENAI_MODEL || "gpt-4o-mini";
  const ctrl = new AbortController();
  const to = setTimeout(() => ctrl.abort(), MS);
  try {
    const r = await fetch(`${base}/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${key}` },
      body: JSON.stringify({
        model: modelName,
        messages: [
          { role: "system", content: "You continue the user's text with a single next word-piece. Output only the token; preserve any leading space." },
          { role: "user", content: joined.slice(-400) },
        ],
        max_tokens: 2,
        logprobs: true,
        top_logprobs: 3,
        temperature: 0.9,
      }),
      signal: ctrl.signal,
    });
    if (!r.ok) return { error: `upstream ${r.status}` };
    const j = await r.json();
    const top = j.choices?.[0]?.logprobs?.content?.[0]?.top_logprobs;
    if (!top?.length) return { error: "no logprobs" };
    const raw = top.map((t) => ({ token: clean(t.token), p: Math.exp(t.logprob) }));
    const sum = raw.reduce((s, v) => s + v.p, 0) || 1;
    return { candidates: raw.slice(0, 3).map((v) => ({ token: v.token, p: v.p / sum })), source: "openai" };
  } catch (e) {
    return { error: String(e?.message || e) };
  } finally {
    clearTimeout(to);
  }
}

async function readBody(req) {
  const chunks = [];
  for await (const c of req.body) chunks.push(typeof c === "string" ? Buffer.from(c) : c);
  return Buffer.concat(chunks).toString("utf8");
}

export default async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("allow", "POST");
    return res.status(405).end();
  }
  const started = Date.now();
  let context = [];
  try {
    const body = await readBody(req);
    const j = body ? JSON.parse(body) : {};
    if (Array.isArray(j?.context)) context = j.context.map(String);
  } catch {
    return res.status(400).json({ error: "invalid json" });
  }
  const joined = context.join("");
  const remote = await callOpenAI(joined);
  if (remote?.candidates) {
    res.setHeader("cache-control", "private, no-store");
    return res.status(200).json({ candidates: remote.candidates, latencyMs: Date.now() - started, source: remote.source });
  }
  const lm = localModel();
  const tokens = tokenize(joined);
  const candidates = lm.predict(tokens, 3).map((c) => ({ token: c.token, p: c.p }));
  res.setHeader("cache-control", "private, no-store");
  return res.status(200).json({
    candidates,
    latencyMs: Date.now() - started,
    source: "local",
    ...(remote?.error ? { upstreamError: remote.error } : {}),
  });
}
