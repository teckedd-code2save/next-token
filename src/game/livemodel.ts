/**
 * A small, genuinely autoregressive language model for Next Token's Live mode.
 *
 * It uses a 4-gram-over-wordpieces model with absolute discounting and
 * linear backoff to trigrams, bigrams and unigrams, plus a repetition
 * penalty like the one real inference stacks expose. The training corpus is
 * baked in: a set of hand-written sentences plus several hundred more
 * generated combinatorially from sentence templates at startup, so
 * continuations branch in many directions instead of collapsing back into a
 * few memorised lines. It runs
 * synchronously in the browser, which means live mode works without any
 * server or API key. (It is deliberately a miniature: an n-gram model, not a
 * transformer — see the in-game notes on what is simplified.)
 *
 * Output tokens carry their own leading whitespace/punctuation the way the
 * game expects (matches the existing token renderer).
 */

export interface Candidate {
  token: string;
  /** Probability in [0, 1]; the three candidates sum to ≤ 1. */
  p: number;
}

const DISCOUNT = 0.62;

/** A handful of varied seed sentences. Short, declarative, mix of code, facts and narrative. */
const CORPUS = `
The cat sat on the warm mat.
Penguins cannot fly but they swim very well.
She opened the window and smelled the rain.
Our trophy will not fit because it is too tall for the shelf.
Every token I write becomes part of my next input.
The capital of Australia is Canberra, not Sydney.
Good night in French is bonne nuit.
for i in range(3): print(i)
the quick brown fox jumps over the lazy dog.
if the key is not in the cache fetch it from the database.
a language model writes one token at a time.
attention lets a word look back at every earlier word.
she poured the tea and passed a biscuit.
the dog barked and the cat ran up the tree.
in the morning the sky was a pale yellow.
return the sum of the first ten integers.
he opened the book and began to read out loud.
the birds were loud but the room was quiet.
I walked to the park and sat on a bench.
the model predicts the most likely next piece.
when it rains the streets turn dark and shiny.
please pass the salt and the pepper.
add one to the counter and print the result.
the sun set slowly behind the hills.
she looked up and saw a balloon drift by.
we wrapped the gift in brown paper and string.
the function returns zero when the list is empty.
it was the best of times, it was the worst of times.
the river curved through the valley and past the mill.
I meant to call you yesterday but I forgot.
the cake came out warm from the oven.
the code compiled on the first try, just barely.
a small stone skipped across the surface of the lake.
hold the map up to the light to see the mark.
he laughed and told us another story.
the moon was thin and the stars were bright.
sort the list, then take the first three items.
do not believe every unlikely answer with high confidence.
the first token is easy, the rest is a loop.
`.trim();

/** Deterministic RNG for corpus generation (same sentences every load). */
function mulberry(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const NAMES = ["Maya", "Leo", "Ana", "Tom", "Priya", "Jonas", "Sara", "Kenji", "Lucy", "Omar", "Nina", "Felix", "Rosa", "Ben", "Ivy", "Daniel", "Eva", "Hugo", "Lena", "Marcus", "Tara", "Sam", "Noor", "Elif"];
const PLACES = ["library", "garden", "station", "market", "kitchen", "workshop", "hill", "village", "terrace", "airport", "bookshop", "lighthouse", "meadow", "harbour", "studio", "bakery"];
const OBJECTS = ["wooden box", "blue notebook", "brass key", "paper map", "warm coat", "small camera", "canvas bag", "glass bottle", "folded letter", "silver spoon", "painted stone", "heavy book", "fresh bread", "tiny compass", "red umbrella", "old photograph", "wooden spoon", "striped scarf"];
const ADJECTIVES = ["quiet", "bright", "small", "old", "warm", "narrow", "golden", "sleepy", "polished", "distant"];
const NOUNS = ["river", "path", "window", "garden", "train", "lantern", "bridge", "meadow", "kitchen", "harbour", "forest", "tower"];
const PAST_TRANSITIVE = ["lifted", "moved", "opened", "carried", "noticed", "wrapped", "closed", "polished", "hid", "showed"];
const PAST_INTRANSITIVE = ["wandered", "walked", "hurried", "drifted", "returned", "strolled", "climbed", "waited"];
const CODE_VARS = ["list", "cache", "counter", "queue", "index", "result", "buffer", "token", "score", "stack"];
const CODE_VERBS = ["print", "return", "count", "sort", "check", "store", "fetch", "empty"];

let _generated: string[] | null = null;

/**
 * Several hundred extra training sentences built from templates. The point is
 * not that any one sentence is special — it is that the combinations are
 * numerous, so conditioning on the player's picks leads somewhere new each
 * run instead of funnelling back into one of a handful of memorised lines.
 */
export function generatedCorpus(): string[] {
  if (_generated) return _generated;
  const rng = mulberry(0xc0ffee);
  const pick = <T,>(arr: readonly T[]) => arr[Math.floor(rng() * arr.length)];
  const lines: string[] = [];
  const seen = new Set<string>();
  const add = (s: string) => {
    if (!seen.has(s)) {
      seen.add(s);
      lines.push(s);
    }
  };
  const ANIMALS = ["fox", "heron", "rabbit", "owl", "deer", "sparrow", "turtle", "badger", "lark", "otter"];
  const GERUNDS = ["walking", "smiling", "hurrying", "looking up", "carrying the parcel"];
  const TOPICS = ["Attention", "A tokenizer", "The cache", "A small model", "Each layer", "The sampler"];
  const PREDICATES = ["lets a token look back", "splits text into pieces", "stores past keys and values", "writes one token at a time", "refines the hidden state", "turns scores into probabilities"];
  const CLAUSES = ["every earlier word matters", "rare words need smaller pieces", "decoding would be slow", "the past shapes the future", "meaning builds step by step", "some tokens are simply likelier"];
  while (lines.length < 700) {
    const name = pick(NAMES);
    const name2 = pick(NAMES);
    const obj = pick(OBJECTS);
    const place = pick(PLACES);
    const place2 = pick(PLACES);
    const adj = pick(ADJECTIVES);
    const noun = pick(NOUNS);
    switch (Math.floor(rng() * 12)) {
      case 0:
        add(`${name} carried the ${obj} to the ${place} and set it down near the ${place2}.`);
        break;
      case 1:
        add(`When the ${adj} ${noun} came into view, ${name} ${pick(PAST_TRANSITIVE)} the ${obj} and smiled.`);
        break;
      case 2:
        add(`The ${adj} ${noun} ${pick(PAST_INTRANSITIVE)} slowly past the ${place} before nightfall.`);
        break;
      case 3:
        add(`In the ${pick(["morning", "evening", "afternoon"])}, ${name} ${pick(PAST_TRANSITIVE)} the ${obj} in the ${place}.`);
        break;
      case 4:
        add(`${name} told ${name2} about the ${obj} and the ${place} beyond the ${pick(NOUNS)}.`);
        break;
      case 5:
        add(`After supper, ${name} ${pick(PAST_TRANSITIVE)} the ${obj}, then ${pick(PAST_INTRANSITIVE)} home through the ${adj} street.`);
        break;
      case 6:
        add(`Meanwhile, ${name2} ${pick(PAST_TRANSITIVE)} a ${pick(OBJECTS)} and left it by the ${place2}.`);
        break;
      case 7:
        add(`${pick(CODE_VERBS)} the ${pick(CODE_VARS)} and print the ${pick(CODE_VARS)} for the ${pick(CODE_VARS)}.`);
        break;
      case 8:
        add(`if the ${pick(CODE_VARS)} is empty, return the first ${pick(CODE_VARS)} from the ${pick(CODE_VARS)}.`);
        break;
      case 9:
        add(`The ${adj} ${pick(ANIMALS)} ${pick(PAST_INTRANSITIVE)} past the ${place} before the ${noun} woke.`);
        break;
      case 10:
        add(`"Where is the ${obj}?" ${name} asked, ${pick(GERUNDS)} toward the ${place}.`);
        break;
      default:
        add(`${pick(TOPICS)} ${pick(PREDICATES)} because ${pick(CLAUSES)}.`);
        break;
    }
  }
  _generated = lines;
  return lines;
}

/**
 * Tokenizer: splits into word pieces that roughly match the game's display:
 * leading space stays attached to the word, punctuation is its own piece.
 */
export function tokenize(text: string): string[] {
  const out: string[] = [];
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (/\s/.test(ch)) {
      let s = "";
      while (i < text.length && /\s/.test(text[i])) s += text[i++];
      out.push(s);
      continue;
    }
    if (/[A-Za-z0-9]/.test(ch)) {
      let s = "";
      while (i < text.length && /[A-Za-z0-9]/.test(text[i])) s += text[i++];
      // Attach any immediately preceding whitespace.
      if (out.length && /^\s+$/.test(out[out.length - 1])) s = out.pop()! + s;
      out.push(s);
      continue;
    }
    // Punctuation / symbols.
    let s = "";
    while (i < text.length && !/\s/.test(text[i]) && !/[A-Za-z0-9]/.test(text[i])) s += text[i++];
    out.push(s);
  }
  return out.filter((t) => t.length > 0);
}

const NGRAM_START = "\u0002";
const NGRAM_END = "\u0003";

function key(parts: string[]) {
  return parts.join("\u0001");
}

class Model {
  /** trigram w1 w2 -> Map<w3, count> */
  tri = new Map<string, Map<string, number>>();
  bi = new Map<string, Map<string, number>>();
  uni = new Map<string, number>();
  biTypes = new Map<string, number>(); // continuation types per bigram prefix
  triTypes = new Map<string, number>();
  /** 4-gram counts: three-token context -> next token. This is the "smart"
   *  layer: it can honour multi-word phrases ("left it by the…") that a
   *  trigram can only approximate, and backs off to tri/bi/uni when unseen. */
  quad = new Map<string, Map<string, number>>();
  quadTypes = new Map<string, number>();
  /** Per-context totals, precomputed in finalize() so prediction is O(1)
   *  lookups instead of re-summing maps for every candidate word. */
  biTotal = new Map<string, number>();
  triTotal = new Map<string, number>();
  quadTotal = new Map<string, number>();
  total = 0;
  vocab = new Set<string>();
  /** Tokens that follow sentence-ending punctuation, for starting a fresh
   *  sentence after "." (with their leading space, as in real vocabularies). */
  afterPeriod = new Map<string, number>();
  afterPeriodTotal = 0;

  add(tokens: string[]) {
    const seq = [NGRAM_START, NGRAM_START, NGRAM_START, NGRAM_START, ...tokens, NGRAM_END];
    for (let i = 4; i < seq.length; i++) {
      const w = seq[i];
      this.vocab.add(w);
      this.total++;
      const prev = seq[i - 1];
      if ((prev === "." || prev === "!" || prev === "?") && w !== NGRAM_END && w !== NGRAM_START) {
        this.afterPeriod.set(w, (this.afterPeriod.get(w) ?? 0) + 1);
        this.afterPeriodTotal++;
      }
      this.uni.set(w, (this.uni.get(w) ?? 0) + 1);
      const b = key([seq[i - 1]]);
      const bmap = this.bi.get(b) ?? new Map<string, number>();
      bmap.set(w, (bmap.get(w) ?? 0) + 1);
      if (!this.bi.has(b)) this.bi.set(b, bmap);
      this.biTypes.set(seq[i - 1], (this.biTypes.get(seq[i - 1]) ?? 0) + (bmap.get(w) === 1 ? 1 : 0));
      const t = key([seq[i - 2], seq[i - 1]]);
      const tmap = this.tri.get(t) ?? new Map<string, number>();
      tmap.set(w, (tmap.get(w) ?? 0) + 1);
      if (!this.tri.has(t)) this.tri.set(t, tmap);
      this.triTypes.set(key([seq[i - 2], seq[i - 1]]), (this.triTypes.get(key([seq[i - 2], seq[i - 1]])) ?? 0) + (tmap.get(w) === 1 ? 1 : 0));
      const qk = key([seq[i - 3], seq[i - 2], seq[i - 1]]);
      const qmap = this.quad.get(qk) ?? new Map<string, number>();
      const qNew = !qmap.has(w);
      qmap.set(w, (qmap.get(w) ?? 0) + 1);
      if (!this.quad.has(qk)) this.quad.set(qk, qmap);
      if (qNew) this.quadTypes.set(qk, (this.quadTypes.get(qk) ?? 0) + 1);
    }
  }

  /** Precompute per-context totals after training (see totals note above). */
  finalize() {
    const totals = (m: Map<string, Map<string, number>>) => {
      const out = new Map<string, number>();
      for (const [k, inner] of m) {
        let s = 0;
        for (const v of inner.values()) s += v;
        out.set(k, s);
      }
      return out;
    };
    this.biTotal = totals(this.bi);
    this.triTotal = totals(this.tri);
    this.quadTotal = totals(this.quad);
  }

  /** Absolute-discounted probability for a word given a bigram history. */
  pBi(w: string, prev: string) {
    const map = this.bi.get(key([prev]));
    if (!map) return 0;
    const types = this.biTypes.get(prev) ?? map.size;
    const seen = map.get(w) ?? 0;
    const totalForPrev = this.biTotal.get(key([prev])) ?? 0;
    if (!totalForPrev) return 0;
    const lambda = (DISCOUNT * types) / totalForPrev;
    return Math.max(0, seen - DISCOUNT) / totalForPrev + lambda * (this.uni.get(w) ?? 0) / this.total;
  }

  pTri(w: string, a: string, b: string) {
    const map = this.tri.get(key([a, b]));
    if (!map) return this.pBi(w, b);
    const totalForPrev = this.triTotal.get(key([a, b])) ?? 0;
    if (!totalForPrev) return this.pBi(w, b);
    const types = this.triTypes.get(key([a, b])) ?? map.size;
    const seen = map.get(w) ?? 0;
    const lambda = (DISCOUNT * types) / totalForPrev;
    return Math.max(0, seen - DISCOUNT) / totalForPrev + lambda * this.pBi(w, b);
  }

  /** 4-gram probability with backoff to the trigram (and below). */
  pQuad(w: string, a: string, b: string, c: string) {
    const k = key([a, b, c]);
    const map = this.quad.get(k);
    if (!map) return this.pTri(w, b, c);
    const totalForPrev = this.quadTotal.get(k) ?? 0;
    if (!totalForPrev) return this.pTri(w, b, c);
    const types = this.quadTypes.get(k) ?? map.size;
    const seen = map.get(w) ?? 0;
    const lambda = (DISCOUNT * types) / totalForPrev;
    return Math.max(0, seen - DISCOUNT) / totalForPrev + lambda * this.pTri(w, b, c);
  }

  predict(context: string[], n = 3): Candidate[] {
    // Strip whitespace-only pieces for conditioning; whitespace is re-attached inside the candidates.
    const clean = context.filter((t) => !/^\s*$/.test(t));
    const a = clean[clean.length - 2] ?? NGRAM_START;
    const b = clean[clean.length - 1] ?? NGRAM_START;
    const p0 = clean[clean.length - 3] ?? NGRAM_START;
    const scores: { token: string; p: number }[] = [];
    for (const w of this.vocab) {
      if (w === NGRAM_START || w === NGRAM_END) continue;
      scores.push({ token: w, p: this.pQuad(w, p0, a, b) });
    }
    // Boost very short function words slightly so early picks aren't dominated by rare tokens.
    const boost = (s: { token: string; p: number }) => {
      if (/^(the|a|and|of|to|,|\.|is|was|in|on|it|I|you)$/.test(s.token.trim())) s.p *= 1.15;
    };
    scores.forEach(boost);
    // Repetition penalty, as in real inference stacks: a token that would
    // repeat the last token or a recent token is discounted, and one that
    // would repeat an earlier three-token sequence is excluded outright.
    // Without this a tiny model
    // falls into loops ("…the first ten integers. the first ten integers…")
    // that make Live mode feel canned.
    const norm = (t: string) => t.trim().toLowerCase();
    const nb = norm(b);
    const recent3 = clean.slice(-3).map(norm);
    const recent6 = clean.slice(-6).map(norm);
    const seenTri = new Set<string>();
    for (let i = 2; i < clean.length; i++) seenTri.add(`${norm(clean[i - 2])} ${norm(clean[i - 1])} ${norm(clean[i])}`);
    const triPrefix = `${norm(a)} ${nb}`;
    for (const s of scores) {
      const w = norm(s.token);
      if (!w) continue;
      if (w === nb) s.p *= 0.06;
      else if (recent3.includes(w)) s.p *= 0.62;
      else if (recent6.includes(w)) s.p *= 0.85;
      if (seenTri.has(`${triPrefix} ${w}`)) s.p = 0;
    }
    // Sentence boundary: after ".", real text starts a capitalised token, not
    // whatever mid-sentence word is most frequent overall. Score candidates
    // by how often they actually follow sentence-ending punctuation.
    if (nb === "." || nb === "!" || nb === "?") {
      for (const s of scores) {
        if (/^[A-Z]/.test(s.token.trim())) s.p = (this.afterPeriod.get(s.token) ?? 0) / Math.max(1, this.afterPeriodTotal) + s.p * 0.01;
        else s.p *= 0.02;
      }
    }
    scores.sort((x, y) => y.p - x.p);
    const top = scores.slice(0, n);
    const sum = top.reduce((s, v) => s + v.p, 0) || 1;
    return top.map((v) => ({ token: v.token, p: v.p / sum }));
  }
}

let _model: Model | null = null;
export function model() {
  if (_model) return _model;
  const m = new Model();
  const train = (line: string) => {
    m.add(tokenize(line));
    // Also train the line as a continuation after ".", so sentence-start
    // tokens take their spaced forms (" After", " Maya") — the way they
    // would appear mid-stream in a real vocabulary.
    m.add(tokenize(`. ${line}`));
  };
  for (const line of CORPUS.split("\n")) {
    const t = line.trim();
    if (t) train(t);
  }
  for (const line of generatedCorpus()) train(line);
  m.finalize();
  _model = m;
  return m;
}

/** Live seed paths: which flavour of sentence a run starts from. */
export type LiveTopic = "story" | "code" | "critters" | "model";

const TOPIC_ANIMALS = ["fox", "heron", "rabbit", "owl", "deer", "sparrow", "turtle", "badger", "lark", "otter", "penguin", "cat", "dog"];

export function topicForLine(line: string): LiveTopic {
  const l = line.toLowerCase();
  const first = l.trim().split(/\s+/)[0] ?? "";
  if (/\bis empty, return\b/.test(l) || (CODE_VERBS.includes(first) && new RegExp(`\\b(${CODE_VARS.join("|")})\\b`).test(l))) return "code";
  if (/\b(tokenizer|tokens?|cache|sampler|probabilities|attention|hidden state|keys and values)\b/.test(l)) return "model";
  if (TOPIC_ANIMALS.some((a) => new RegExp(`\\b${a}s?\\b`).test(l))) return "critters";
  return "story";
}

/**
 * Picks a short seed prompt (2–3 tokens) to start a live run, from the
 * chosen topic path (drawn from hand-written and generated lines alike, so
 * runs rarely start the same way twice).
 */
export function randomSeed(rand: () => number, topic: LiveTopic = "story"): string[] {
  const all = [...CORPUS.split("\n").map((t) => t.trim()).filter(Boolean), ...generatedCorpus()];
  const usable = all.filter((line) => tokenize(line).length >= 5 && (topic === "code" || /^[A-Z]/.test(line)));
  let pool = usable.filter((line) => topicForLine(line) === topic);
  if (pool.length < 5) pool = usable;
  const line = pool[Math.floor(rand() * pool.length)] ?? "The cat sat on the mat.";
  const toks = tokenize(line);
  const n = 2 + Math.floor(rand() * 2);
  const seed = toks.slice(0, Math.min(n, toks.length));
  while (seed.length > 1 && !/[A-Za-z0-9]$/.test(seed[seed.length - 1])) seed.pop();
  return seed;
}
