# Next Token

A 3D browser game where you play a piece of text running through a language
model — tokenization, embedding, attention, transformer layers and
autoregressive sampling — and the tokens you pick steer what gets written.

Three modes:

- **Classic** — hand-designed levels that each teach one piece of how
  inference works, with the completed sentence and a recap of your play on the results screen.
- **Live** — real autoregressive next-token prediction from a small language
  model that runs entirely in your browser (a 4-gram model with backoff to
  trigrams, bigrams and unigrams, plus a repetition penalty, trained on
  ~700 baked-in sentences). No
  server, no API key, no cost: the gates at the Sample stage are the model's
  candidates with their probabilities (the top token plus two sampled from
  the next ranks), the token you pick is fed back as the next input, and the
  sentence you build is never written down anywhere in advance. Each live
  stage ends by showing the full sentence you generated and a recap of your picks.
  Pick a **sampling strategy** (Greedy: always the top token; Balanced: top
  token plus two sampled from the next ranks; Wild: a wider, flattened pool
  that reaches for unlikely tokens) and a **topic path** (Story, Code,
  Critters or Model) that seeds where your sentence starts. KV-cache pickups
  along the track store the past so the next gate's probabilities are shown.
- **Training** — the same runner, learning instead of generating: Dataset →
  Forward → Loss → Backward → Update → Next. Short target sentences are
  taught a pass at a time (First epoch, Lower loss, Generalise), with the
  learned sentence and a matched-picks recap on the results screen.

**Accurate description:** a 3D browser runner in which you are a token
passing through a language model's inference pipeline — tokenize, embed,
attend, transform, sample, append — and looping around again, one generated
token per pass. *Sampling* is only the choosing step at the end of each pass
(pick from the model's probability distribution; the top pick is greedy
decoding); *generation* is the whole loop repeating. Classic mode hand-authors
its levels to teach each stage; Live mode generates its text for real,
autoregressively, from the in-browser 4-gram model, so your picks literally
write the next tokens. It is a faithful miniature, not a full transformer:
one pass stands in for dozens of layers and many attention heads, the prompt
is replayed each pass (KV pickups teach the idea of storing keys and values
instead of recomputing them), and the HUD labels
prefill (the prompt, processed together) versus decode (one new token at a
time). Finished runs publish to a shared global leaderboard; the owner's
analytics stay private. Keyboard and touch controls, synthesized audio, no
accounts, no server costs to the player.

Live Mode has seven stages that get harder — longer sentences, higher speed,
more obstacles, moving walls, and probability hints that fade away:

| Level | Name | Tokens |
| --- | --- | --- |
| 1 | First words | 6 |
| 2 | Longer sentences | 8 |
| 3 | Quick steps | 10 |
| 4 | Crowded track | 11 |
| 5 | Full speed | 13 |
| 6 | Long haul | 14 |
| 7 | No brakes | 16 |

After level 7 the last stage repeats at rising speed. Stages unlock as you
clear them, and your score carries from one live level to the next. The same
game loop, scoring and movement run in all three modes. Choosing a plausible
but unlikely token (probability ≥ 15%) earns a surprise bonus — it bends the
sentence somewhere new without breaking coherence.

Training mode has three stages that mirror the first live levels' difficulty:
First epoch (6 tokens), Lower loss (8) and Generalise (10), unlocking the same
way and sharing the leaderboard treatment.

**Replay under the hood** — every end screen offers a replay of the run you
just played: the identical track seed, your own gate picks (and, in Live,
the exact candidate sets you were shown), played back slowly with narration
on each gate — "you picked X, top was Y". One button is both the replay and
the explanation.

**Global leaderboard** — both modes. When a run ends, its score publishes
to a shared board under the player's chosen display name (kept on-device;
no accounts or email), where it is compared against everyone else's
published scores. Your own rows are highlighted. The board is backed by
the `/api/leaderboard` serverless endpoint (Redis sorted sets, one overall
board per mode plus one per level, with duplicate-run protection and basic
rate-limiting). Only name + score + gates are ever sent. Separately,
owner-only operational analytics (run starts/completions, gates, passes,
prediction latency) go to Vercel Analytics and are visible **only** in the
owner's Vercel dashboard — analytics stay private; the leaderboard is the
public, multiplayer part by design.

Owner setup (one time, to switch the global board on): create a free
Redis database at upstash.com, then in Vercel → Project → Settings →
Environment Variables set `UPSTASH_REDIS_REST_URL` and
`UPSTASH_REDIS_REST_TOKEN` (server-side only — never in client code; see
`.env.example`), and redeploy. Until those are set the API reports
`configured: false` and the title screen falls back to "best runs on this
device" from localStorage.

Built with React, Vite, Tailwind CSS and three.js. All audio and art is
synthesized in code — no external assets, and the production build is a
single static file.

## Run it locally

```bash
npm install
npm run dev       # start a dev server
npm run build     # build a static site into dist/
npm run preview   # preview the production build
```

## Controls

- Keyboard: arrow keys or WASD to move, Space/↑ to jump, ↓/S to duck, P to pause, M to mute.
- Touch: swipe left/right/up/down, or tap a side to change lane.

## Deploy

The site is fully static — there are no environment variables and no server
function. A `vercel.json` is provided (Vite framework, `npm run build`,
output `dist/`). Push the repo to GitHub and import it at
<https://vercel.com/new>, or run `npx vercel --prod` locally. Vercel
redeploys automatically on every push to `main` when the project is
connected to the repository.

Vercel Analytics is enabled for page views plus custom events:
`run_start`, `gate_resolved`, `run_complete`, `run_over`, `return_menu`.
Events include the mode, level, score and a per-session id stored in
`sessionStorage`.
