# Architecture

```
video ──► ingest ──► audio.wav ──► click detection ─┐
  │                                                  ├─► rally segmentation ──► candidate points
  │        calibration (4 corner clicks, homography) │
  └──────► region motion (net band, beyond-endlines) ┘
                                                        per candidate point
                              ┌─────────────────────────────────────────────┐
                              │ heuristics (motion+audio)  ─┐               │
                              │ Qwen2.5-VL clip judgment   ─┼─► fusion ─► emissions
                              │ pose last-hitter (optional)─┘               │
                              └─────────────────────────────────────────────┘
                                                        │
              rules-constrained score decode (Viterbi + forward-backward)
                                                        │
                 decisions (winner, ending, server, score, confidence)
                                │                       │
                     verification UI ◄──── corrections ─┘   (hard constraints, re-decode)
                                │
                        outcome analytics + report
```

## Why points, not strokes

Stroke classification from a single behind-the-table camera is hard and
brittle. Point *endings* are rarer, more distinctive (a ball hitting the
net, a ball sailing past an endline, a ball not coming back), and — the
key insight — they are strung together by the sport's own rules into a
strongly constrained sequence. Getting 75–85 % of point winners right
from cheap signals is enough, because the score lattice + a short human
pass turns that into a fully correct match record.

## The workspace

Each match lives in a directory:

```
matches/<id>/
  meta.json          players, fps, duration, best-of, known scores
  audio.wav          32 kHz mono for click detection
  calibration.json   corners, homography, region polygons
  motion.npz         per-region activity time series (cached)
  segments.json      candidate rallies (clicks, stroke estimate, gaps)
  points.json        fused observations (evidence, probabilities)
  decisions.json     decoded outcomes
  corrections.json   human verdicts (survive re-decodes)
  analytics.json     computed stats
  clips/             per-point mp4s for the verify UI
  report.html        shareable report
```

Every stage persists its output, so re-running a later stage (e.g.
re-decode after corrections) never touches the video again.

## Signals

### Audio clicks (`signals/audio.py`)

Racket impacts and table bounces are broadband transients concentrated in
~1.2–9 kHz. We compute band-limited spectral flux from a numpy STFT,
normalise against a rolling median noise floor (robust to hall noise
levels changing), and peak-pick with a 55 ms refractory period. Clicks
give us: rally boundaries (gaps > 1.8 s), stroke-count estimates
(`(clicks+1)//2` — clicks alternate hit/bounce), and the serve's
hit-bounce-bounce signature.

### Region motion (`signals/motion.py`, `calibrate/regions.py`)

We deliberately do not track the ball. Four corner clicks give a
homography to the table plane (2.74 × 1.525 m); we project semantic zones
back into image space — table halves, a net band (raised above the
surface to catch net-cord hits), and beyond-endline aprons — and record
mean frame-difference per zone per frame at ~15 fps, downscaled. The
*ending* of a rally is classified from where motion happens in the final
~0.9 s relative to that rally's own baseline:

* net-band spike → net error by the last hitter;
* beyond-far spike → only the near player can hit a ball there → near
  player's out error (and mirrored for beyond-near);
* no ending-zone activity, final bounce on X's half → X failed to return
  → unreturned winner by the other side.

### VLM (`classify/vlm.py`)

Short-clip semantic judgment from a locally hosted Qwen2.5-VL via the
OpenAI-compatible API (vLLM/SGLang/LMDeploy). Per candidate point we send
2 frames from the serve and ~8 from the ending window with a strict-JSON
prompt asking winner / how / last hitter / server. Answers become *soft*
evidence: the named label gets `reliability` mass (default 0.75), the
rest is spread over alternatives, and the serve answer is shrunk hard
toward 0.5 before it reaches the decoder (see "serve evidence" below).
The pipeline runs fine with `--no-vlm`; the VLM raises accuracy, it is
not load-bearing.

### Pose (optional, `signals/pose.py`)

MediaPipe wrist speeds in the final second, split near/far by the net
line. Only used to decide *who hit the last ball* (which the net-error
rule needs); deliberately squashed toward 0.5.

## Fusion (`classify/fuse.py`)

Each source emits an unnormalised joint likelihood over
`(winning_side × ending) ∪ {let, not_a_point}` in **camera-frame** terms
(near/far — nobody upstream needs to know which player is which). Sources
are combined log-linearly with per-source weights and a smoothing floor so
no single detector can zero out a label. The segmentation's
`is_point_score` shifts prior mass toward `null` for dubious segments.
Output per segment: `P(near won | point)`, `P(null)`, an ending
distribution, and serve-side probabilities.

## The score decoder (`decode/score.py`)

Hidden state: `(initial_server, game_index, score_a, score_b, games_a,
games_b)` — everything else (whose serve, which player is at the near
end) is a deterministic function of it. Per segment the label is `A`,
`B`, or `null` (let/spurious). Viterbi finds the most likely *legal*
match; forward–backward yields per-segment label posteriors that drive
the verification queue.

The rules enter as:

1. **Transitions**: only legal scoring (11, win-by-2, next game, match
   end). After the decoded match is over, remaining segments can only be
   `null` — which is exactly what post-match knock-around footage is.
2. **Orientation**: player A is *defined* as near in game 1; ends swap
   each game and at 5 in the decider. The same "near side won" evidence
   therefore means A or B depending on where in the match the decoder
   believes it is — so a misplaced game boundary rapidly contradicts
   subsequent evidence and gets corrected.
3. **Serve rotation**: deterministic per state, so per-point serve
   evidence (VLM's `server` answer, later an audio serve-pattern cue)
   anchors the phase of the score. Serve evidence is *parity* evidence —
   powerful but brittle — so it is shrunk toward 0.5 at fusion time and
   weighted moderately (`server_evidence_weight`). Simulations show
   overconfident serve evidence at ~85 % accuracy can hurt; shrunk
   evidence recovers the initial server essentially always and tightens
   score lines.
4. **Priors**: long inter-segment gaps (≥ 40 s) grant a bonus to paths
   that end a game there and a penalty to game endings without a gap;
   terminal states are rewarded for finishing the match (recordings stop
   when the match does) — without this, the decoder happily leaves the
   last game "unfinished" to dodge a couple of contrarian observations.
5. **Constraints**: user-supplied final game scores prune the lattice
   (`--final-scores "11-7,9-11,11-5"` typically snaps the whole score
   line exact); human corrections from the verify UI are hard constraints
   in *side* space ("near won this point"), which the decoder maps to the
   right player itself.

What the decoder does and does not buy (measured on simulations,
`decode/simulate.py`): per-point winner accuracy stays roughly at the raw
evidence level (the lattice constrains counts, not which specific point
went to whom), but you additionally get exact legal score lines most of
the time, near-perfect game-boundary placement, serve attribution for
every point, spurious-segment rejection, the near/far→player mapping, and
calibrated confidences for review triage. With verified corrections or a
known score line it converges to the truth.

State space stays small (a few thousand states) because only reachable
scores exist; a 90-minute match decodes in well under a second.

## Verification UI (`verify/`)

FastAPI + a single keyboard-driven page. Points are listed with score,
server, ending and confidence; clips are cut on demand with ffmpeg. The
reviewer sorts by confidence, watches the doubtful clips, presses one key
per fix, then hits re-decode. Corrections persist in `corrections.json`
independently of decode output, so they survive re-runs of any stage.

## Analytics (`analytics/stats.py`)

Consumes only the decision list, so it recomputes instantly after every
correction: game/match score lines, per-player serve vs receive win
rates, rally-length buckets (from click-derived stroke counts), pressure
points (game point / deuce / tight endgame per `rules.is_pressure_point`),
winners-vs-errors attribution (error charged to the loser, winner
credited to the hitter, aces = unreturned serves), longest runs, lead
changes, and verification coverage. `analytics/report.py` renders a
self-contained HTML report with the raw JSON embedded.

## Failure modes & mitigations

* **Missed rallies** (clicks below the noise floor): game-boundary priors
  and known-score constraints absorb small losses; the verify UI's score
  column makes a skipped point visually obvious (score jumps).
* **Camera moved / bumped**: calibration is per-match; re-run
  `ttpa calibrate` (motion cache invalidates automatically).
* **Loud venues**: raise `audio.peak_threshold_sigmas` via a JSON config
  overlay (`ttpa analyze --config venue.json`).
* **Doubles, expedite rule, timeouts**: out of scope for v0; the decoder
  is singles-rules only.
* **Evidence systematically wrong for a whole close game**: the decoder
  follows the evidence (correctly). This is what the verification pass is
  for — one or two corrections in that game snap it back.

## Extension points

* Audio serve-pattern classifier → `server_side` evidence (parity anchor)
  without the VLM.
* Ball-in-region single-frame detector to replace frame-diff endline
  logic in windy/hand-held footage.
* Calibrating fusion weights and VLM reliability per deployment from
  accumulated verified matches (they are labels — every verified match is
  training data).
* Multi-match player profiles: `analytics.json` is already
  aggregation-ready.
