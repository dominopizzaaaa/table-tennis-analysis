"""ttpa command-line interface.

Typical flow:

    ttpa ingest match.mp4 --match-dir matches/friday --near "Dom" --far "Alex"
    ttpa calibrate matches/friday              # click 4 corners in the browser
    ttpa analyze matches/friday --no-vlm       # or point --vlm-url at your GPU box
    ttpa verify matches/friday                 # human pass + re-decode
    ttpa report matches/friday                 # analytics.json + report.html
"""

from __future__ import annotations

import argparse
import json
import sys

from .config import PipelineConfig
from .schema import Workspace


def _cfg(args) -> PipelineConfig:
    cfg = PipelineConfig.load(getattr(args, "config", None))
    if getattr(args, "vlm_url", None):
        cfg.vlm.base_url = args.vlm_url
    if getattr(args, "vlm_model", None):
        cfg.vlm.model = args.vlm_model
    return cfg


def cmd_ingest(args) -> int:
    from .io.ingest import ingest
    meta = ingest(args.video, args.match_dir,
                  player_near=args.near, player_far=args.far,
                  best_of=args.best_of, copy_video=args.copy)
    print(f"ingested {meta.match_id}: {meta.duration:.0f}s @ {meta.fps:.2f}fps "
          f"{meta.width}x{meta.height}\nworkspace: {args.match_dir}")
    return 0


def cmd_calibrate(args) -> int:
    if args.corners:
        vals = [float(v) for v in args.corners.split(",")]
        if len(vals) != 8:
            print("--corners needs 8 numbers: x1,y1,...,x4,y4 "
                  "(far-left, far-right, near-right, near-left)", file=sys.stderr)
            return 2
        from .calibrate.regions import build_calibration
        ws = Workspace(args.match_dir)
        meta = ws.load_meta()
        corners = [(vals[i], vals[i + 1]) for i in range(0, 8, 2)]
        calib = build_calibration(corners, meta.width, meta.height)
        ws.calibration_path.write_text(calib.model_dump_json(indent=2))
        if ws.motion_path.exists():
            ws.motion_path.unlink()
        print(f"saved {ws.calibration_path}")
        return 0
    from .calibrate.tool import run
    run(args.match_dir, host=args.host, port=args.port)
    return 0


def cmd_analyze(args) -> int:
    from .pipeline import run_all
    cfg = _cfg(args)
    if args.final_scores:
        ws = Workspace(args.match_dir)
        meta = ws.load_meta()
        games = []
        for part in args.final_scores.split(","):
            a, b = part.strip().split("-")
            games.append((int(a), int(b)))
        meta.known_game_scores = games
        ws.save_meta(meta)
    analytics = run_all(args.match_dir, cfg, use_vlm=not args.no_vlm)
    ms = analytics["match_score"]
    print(f"decoded match: {analytics['players']['A']} {ms['A']} — "
          f"{ms['B']} {analytics['players']['B']} "
          f"({analytics['total_points']} points)")
    print(f"next: ttpa verify {args.match_dir}")
    return 0


def cmd_clips(args) -> int:
    from .io.clips import extract_all_clips
    from .pipeline import load_segments
    ws = Workspace(args.match_dir)
    meta = ws.load_meta()
    segments = load_segments(ws)
    extract_all_clips(meta.video_path, segments, ws,
                      progress=lambda p: print(f"\r  clips {p:4.0%}", end=""))
    print(f"\n{len(segments)} clips in {ws.clips_dir}")
    return 0


def cmd_verify(args) -> int:
    from .verify.server import run
    run(args.match_dir, host=args.host, port=args.port, cfg=_cfg(args))
    return 0


def cmd_report(args) -> int:
    from .analytics.report import render_report
    from .pipeline import run_analytics
    ws = Workspace(args.match_dir)
    meta = ws.load_meta()
    analytics = run_analytics(ws)
    html = render_report(analytics,
                         title=f"{meta.player_near} vs {meta.player_far} — {meta.match_id}")
    ws.report_path.write_text(html)
    print(f"wrote {ws.analytics_path}\nwrote {ws.report_path}")
    return 0


def cmd_demo_decode(args) -> int:
    """Show the error-correcting power of the rules on synthetic data."""
    from .decode import decode_match
    from .decode.simulate import (argmax_accuracy, decoded_accuracy,
                                  simulate_match)
    sim = simulate_match(seed=args.seed, winner_obs_accuracy=args.accuracy,
                         spurious_rate=0.08, server_obs_accuracy=args.serve_accuracy)
    res = decode_match(sim.emissions, best_of=sim.best_of)
    print(f"simulated {len(sim.points)} segments, true games: {sim.game_scores}")
    print(f"per-point evidence accuracy: {args.accuracy:.0%}")
    print(f"naive per-point argmax accuracy:   {argmax_accuracy(sim):.1%}")
    print(f"rules-decoded per-point accuracy:  {decoded_accuracy(sim, res.labels):.1%}")
    print(f"decoded final games: {res.final_state.games_a}-{res.final_state.games_b}, "
          f"initial server {res.initial_server.value} "
          f"(truth {sim.initial_server.value})")
    lows = sorted(range(len(res.confidences)), key=lambda i: res.confidences[i])[:5]
    print(f"5 least-confident segments (verify-first queue): {lows}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ttpa", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="stage a match video into a workspace")
    p.add_argument("video")
    p.add_argument("--match-dir", required=True)
    p.add_argument("--near", default="Near player", help="name of the player near the camera (game 1)")
    p.add_argument("--far", default="Far player")
    p.add_argument("--best-of", type=int, default=5)
    p.add_argument("--copy", action="store_true", help="copy the video into the workspace")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("calibrate", help="mark the table corners")
    p.add_argument("match_dir")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--corners", help="headless: x1,y1,x2,y2,x3,y3,x4,y4")
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("analyze", help="run segmentation, classification, decode, analytics")
    p.add_argument("match_dir")
    p.add_argument("--config", help="JSON config overlay")
    p.add_argument("--no-vlm", action="store_true")
    p.add_argument("--vlm-url", help="OpenAI-compatible endpoint, e.g. http://gpu:8000/v1")
    p.add_argument("--vlm-model")
    p.add_argument("--final-scores",
                   help='known game scores as "11-7,9-11,11-5" (near player in game 1 first)')
    p.set_defaults(fn=cmd_analyze)

    p = sub.add_parser("clips", help="pre-extract per-point clips for verification")
    p.add_argument("match_dir")
    p.set_defaults(fn=cmd_clips)

    p = sub.add_parser("verify", help="human verification UI")
    p.add_argument("match_dir")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--config")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("report", help="write analytics.json and report.html")
    p.add_argument("match_dir")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("demo-decode", help="synthetic demo of the score decoder")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--accuracy", type=float, default=0.78)
    p.add_argument("--serve-accuracy", type=float, default=0.0)
    p.set_defaults(fn=cmd_demo_decode)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
