// Self-contained Next Token language model for the Vercel serverless function.
// Mirrors src/game/livemodel.ts — keep the two in sync.

const DISCOUNT = 0.62;
const START = "\u0002";
const END = "\u0003";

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

function tokenize(text) {
  const out = [];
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
      if (out.length && /^\s+$/.test(out[out.length - 1])) s = out.pop() + s;
      out.push(s);
      continue;
    }
    let s = "";
    while (i < text.length && !/\s/.test(text[i]) && !/[A-Za-z0-9]/.test(text[i])) s += text[i++];
    out.push(s);
  }
  return out.filter((t) => t.length > 0);
}

function key(parts) { return parts.join("\u0001"); }

class Model {
  constructor() {
    this.tri = new Map(); this.bi = new Map(); this.uni = new Map();
    this.biTypes = new Map(); this.triTypes = new Map();
    this.total = 0; this.vocab = new Set();
  }
  add(tokens) {
    const seq = [START, START, ...tokens, END];
    for (let i = 2; i < seq.length; i++) {
      const w = seq[i];
      this.vocab.add(w); this.total++;
      this.uni.set(w, (this.uni.get(w) || 0) + 1);
      const bk = key([seq[i-1]]);
      let bm = this.bi.get(bk); if (!bm) { bm = new Map(); this.bi.set(bk, bm); }
      const wasNew = !bm.has(w);
      bm.set(w, (bm.get(w) || 0) + 1);
      if (wasNew) this.biTypes.set(seq[i-1], (this.biTypes.get(seq[i-1]) || 0) + 1);
      const tk = key([seq[i-2], seq[i-1]]);
      let tm = this.tri.get(tk); if (!tm) { tm = new Map(); this.tri.set(tk, tm); }
      const tNew = !tm.has(w);
      tm.set(w, (tm.get(w) || 0) + 1);
      if (tNew) this.triTypes.set(tk, (this.triTypes.get(tk) || 0) + 1);
    }
  }
  pUni(w) { return (this.uni.get(w) || 0) / this.total; }
  pBi(w, prev) {
    const map = this.bi.get(key([prev])); if (!map) return this.pUni(w);
    const totalForPrev = [...map.values()].reduce((a, b) => a + b, 0);
    const types = this.biTypes.get(prev) || map.size;
    const seen = map.get(w) || 0;
    const lambda = (DISCOUNT * types) / totalForPrev;
    return Math.max(0, seen - DISCOUNT) / totalForPrev + lambda * this.pUni(w);
  }
  pTri(w, a, b) {
    const map = this.tri.get(key([a, b])); if (!map) return this.pBi(w, b);
    const total = [...map.values()].reduce((x, y) => x + y, 0);
    const types = this.triTypes.get(key([a, b])) || map.size;
    const seen = map.get(w) || 0;
    const lambda = (DISCOUNT * types) / total;
    return Math.max(0, seen - DISCOUNT) / total + lambda * this.pBi(w, b);
  }
  predict(context, n = 3) {
    const clean = context.filter((t) => !/^\s*$/.test(t));
    const a = clean[clean.length - 2] || START;
    const b = clean[clean.length - 1] || START;
    const scores = [];
    for (const w of this.vocab) {
      if (w === START || w === END) continue;
      scores.push({ token: w, p: this.pTri(w, a, b) });
    }
    scores.sort((x, y) => y.p - x.p);
    const top = scores.slice(0, n);
    const sum = top.reduce((s, v) => s + v.p, 0) || 1;
    return top.map((v) => ({ token: v.token, p: v.p / sum }));
  }
}

let cached;
export function localModel() {
  if (cached) return cached;
  const m = new Model();
  for (const line of CORPUS.split("\n")) {
    const t = line.trim(); if (t) m.add(tokenize(t));
  }
  cached = m;
  return m;
}

export { tokenize };
