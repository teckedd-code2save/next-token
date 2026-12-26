/**
 * A small, genuinely autoregressive language model for Next Token's Live mode.
 *
 * It uses a trigrams-over-wordpieces model with absolute discounting and
 * linear backoff to bigrams and unigrams. The training corpus is baked in: a
 * mix of short English sentences, code-like phrases and dialogue so the
 * generated text is varied but not random. The model is tiny (the whole
 * corpus fits in a few kilobytes) and runs synchronously in the browser,
 * which means live mode works without any server or API key.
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
  total = 0;
  vocab = new Set<string>();

  add(tokens: string[]) {
    const seq = [NGRAM_START, NGRAM_START, ...tokens, NGRAM_END];
    for (let i = 2; i < seq.length; i++) {
      const w = seq[i];
      this.vocab.add(w);
      this.total++;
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
    }
  }

  /** Absolute-discounted probability for a word given a bigram history. */
  pBi(w: string, prev: string) {
    const map = this.bi.get(key([prev]));
    if (!map) return 0;
    const types = this.biTypes.get(prev) ?? map.size;
    const seen = map.get(w) ?? 0;
    const totalForPrev = [...map.values()].reduce((a, b) => a + b, 0);
    const lambda = (DISCOUNT * types) / totalForPrev;
    return Math.max(0, seen - DISCOUNT) / totalForPrev + lambda * (this.uni.get(w) ?? 0) / this.total;
  }

  pTri(w: string, a: string, b: string) {
    const map = this.tri.get(key([a, b]));
    if (!map) return this.pBi(w, b);
    const totalForPrev = [...map.values()].reduce((x, y) => x + y, 0);
    const types = this.triTypes.get(key([a, b])) ?? map.size;
    const seen = map.get(w) ?? 0;
    const lambda = (DISCOUNT * types) / totalForPrev;
    return Math.max(0, seen - DISCOUNT) / totalForPrev + lambda * this.pBi(w, b);
  }

  predict(context: string[], n = 3): Candidate[] {
    // Strip whitespace-only pieces for conditioning; whitespace is re-attached inside the candidates.
    const clean = context.filter((t) => !/^\s*$/.test(t));
    const a = clean[clean.length - 2] ?? NGRAM_START;
    const b = clean[clean.length - 1] ?? NGRAM_START;
    const scores: { token: string; p: number }[] = [];
    for (const w of this.vocab) {
      if (w === NGRAM_START || w === NGRAM_END) continue;
      scores.push({ token: w, p: this.pTri(w, a, b) });
    }
    // Boost very short function words slightly so early picks aren't dominated by rare tokens.
    const boost = (s: { token: string; p: number }) => {
      if (/^(the|a|and|of|to|,|\.|is|was|in|on|it|I|you)$/.test(s.token.trim())) s.p *= 1.15;
    };
    scores.forEach(boost);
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
  for (const line of CORPUS.split("\n")) {
    const t = line.trim();
    if (t) m.add(tokenize(t));
  }
  // Also add a small set of single-word starts so the opening prompt can be short.
  for (const word of ["the", "a", "I", "she", "he", "when", "if", "for", "return", "in"]) {
    m.add([word]);
  }
  _model = m;
  return m;
}

/** Picks a short seed sentence (3–4 tokens rendered) to start a live run. */
export function randomSeed(rand: () => number): string[] {
  const seeds = [
    ["the cat", " sat", " on"],
    ["I walk", " to", " the"],
    ["when it", " rains", ","],
    ["return", " the", " first"],
    ["attention", " lets", " a"],
    ["the model", " predicts", " the"],
    ["she open", "ed", " the"],
    ["for i", " in", " range"],
    ["if", " the key", " is"],
  ];
  return seeds[Math.floor(rand() * seeds.length)];
}
