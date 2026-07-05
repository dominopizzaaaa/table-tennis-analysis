# ttpa — Table Tennis Point Analytics

Automated point-by-point match analytics from a single iPhone video filmed
from behind one end of the table. Upload a match, get back who won each
point, how it ended (net error, out error, unreturned ball, ace, serve
fault), serve vs. receive win rates, rally-length win rates,
pressure-point performance and a full score line — with a fast human
verification pass instead of manual labeling.

## Design principle

**The point is the atomic unit, not the stroke.** Point endings are rare
and distinctive events, and the rules of the sport — serve alternates
every 2 points (every point at deuce), games to 11 win-by-2, ends swap
between games and at 5 in the decider — form a free error-correcting code
over a sequence of noisy per-point guesses. No single detector needs to be
right; the fusion + rules decoder + a minutes-long human pass gets the
match right.

Five cheap signals are fused per candidate point:

| Signal | What it sees | Cost |
|---|---|---|
| Audio clicks | rally boundaries, stroke counts, serve pattern | ~free |
| Region frame-diff | net-band hits, balls flying past an endline, last-bounce side | ~free |
| Qwen2.5-VL (local) | "who won and how" from a few ending frames | own GPU |
| Pose (optional) | which side swung last | mediapipe |
| Rules decoder | turns all of the above into the only *legal* match that explains them | ~free |

## Install

```bash
pip install -e .            # core (numpy, opencv, fastapi, httpx, pydantic)
pip install -e .[pose]      # + mediapipe last-hitter signal
pip install -e .[dev]       # + pytest
```

`ffmpeg`/`ffprobe` must be on PATH. The VLM is optional: any
OpenAI-compatible endpoint serving Qwen2.5-VL works
(`vllm serve Qwen/Qwen2.5-VL-7B-Instruct`).

## Workflow

```bash
# 1. stage the video into a match workspace
ttpa ingest match.mov --match-dir matches/friday --near "Dom" --far "Alex" --best-of 5

# 2. click the 4 table corners in the browser (once per camera setup)
ttpa calibrate matches/friday                 # opens http://127.0.0.1:8765
#    or headless: ttpa calibrate matches/friday --corners x1,y1,...,x4,y4

# 3. run the pipeline
ttpa analyze matches/friday --vlm-url http://gpu-box:8000/v1
#    no GPU handy? -> ttpa analyze matches/friday --no-vlm
#    know the score line? -> --final-scores "11-7,9-11,11-5" (snaps the decode)

# 4. human verification: watch clips, fix anything wrong, re-decode
ttpa verify matches/friday                    # opens http://127.0.0.1:8766

# 5. deliverables
ttpa report matches/friday                    # analytics.json + report.html
```

Try the decoder on synthetic data without any video:

```bash
ttpa demo-decode --accuracy 0.8 --serve-accuracy 0.85
```

## Verification UI

Keyboard-first review at `ttpa verify`: `j/k` next/prev clip, `q/w` near/far
won, `n/o/u/f` net/out/unreturned/serve-fault, `l` let, `x` not-a-point,
`v` confirm. Sort by lowest confidence to fix the decoder's own doubts
first; corrections become hard constraints and one click of **Re-decode**
propagates them through the score lattice.

## Output

`analytics.json` contains per-game score lines, per-player serve/receive/
pressure/deuce/game-point win rates, rally-length buckets, winners vs.
errors breakdowns, aces, longest runs and verification coverage;
`report.html` is a self-contained shareable report.

## Development

```bash
python -m pytest             # 47 tests, incl. an end-to-end synthetic match
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design rationale,
the decoder math, calibration details and known failure modes.
