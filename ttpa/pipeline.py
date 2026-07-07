"""End-to-end orchestration: signals -> segments -> evidence -> fusion ->
decode -> decisions -> analytics.

Each stage persists its output in the match workspace, so stages can be
re-run independently (e.g. re-decode after a correction without touching
the video again).
"""

from __future__ import annotations

import json
import sys
from typing import Callable, Optional

from .analytics import compute_analytics
from .calibrate.regions import net_line_y
from .classify.features import extract_features
from .classify.fuse import fuse_evidence, pick_ending
from .classify.heuristics import heuristic_evidence
from .classify.vlm import VLMClient, judgment_to_evidence
from .config import PipelineConfig
from .decode import EmissionInput, decode_match
from .rules import GameState
from .schema import (
    Calibration, Ending, Evidence, MatchMeta, Player, PointDecision,
    PointObservation, Segment, Side, Workspace,
)
from .segment import segment_rallies
from .signals.audio import ClickTrack, detect_clicks, load_audio
from .signals.motion import MotionTrack, compute_motion
from .signals import pose as pose_mod


def _log(msg: str) -> None:
    print(f"[ttpa] {msg}", file=sys.stderr)


# ---------------------------------------------------------------------------
# stage: signals + segmentation
# ---------------------------------------------------------------------------

def run_segmentation(ws: Workspace, cfg: PipelineConfig) -> list[Segment]:
    meta = ws.load_meta()

    clicks = None
    try:
        _log("detecting ball-contact clicks ...")
        y = load_audio(meta.video_path, cfg.audio.sample_rate)
        clicks = detect_clicks(y, cfg.audio)
        _log(f"  {len(clicks.times)} clicks in {clicks.duration:.0f}s of audio")
    except Exception as exc:  # silent video / no audio stream / decode failure
        _log(f"  no usable audio ({exc}); falling back to visual detection")

    motion: Optional[MotionTrack] = None
    if ws.calibration_path.exists():
        calib = Calibration.model_validate_json(ws.calibration_path.read_text())
        if ws.motion_path.exists():
            motion = MotionTrack.load(str(ws.motion_path))
            _log("  loaded cached motion track")
        else:
            _log("computing region motion (one pass over the video) ...")
            motion = compute_motion(meta.video_path, calib, cfg.motion)
            motion.save(str(ws.motion_path))
    elif clicks is None:
        raise RuntimeError(
            "no audio AND no calibration: the visual rally detector needs "
            "calibrated player zones — run `ttpa calibrate` first")

    audio_segs = (segment_rallies(clicks, motion, cfg.segment)
                  if clicks is not None else [])
    if audio_segs:
        _log(f"  audio: {len(audio_segs)} candidate rallies")

    from .segment.visual import merge_segment_lists, segment_rallies_visual
    visual_segs: list[Segment] = []
    if cfg.segment.use_visual and motion is not None:
        visual_segs = segment_rallies_visual(motion, cfg.segment)
        if visual_segs:
            _log(f"  visual: {len(visual_segs)} candidate rallies")

    total = meta.duration or (clicks.duration if clicks else 0.0)
    if audio_segs and visual_segs:
        segments = merge_segment_lists(audio_segs, visual_segs, total)
        _log(f"  fused: {len(segments)} candidates")
    else:
        segments = audio_segs or visual_segs
        for i, s in enumerate(segments):
            s.index = i
    if not segments:
        raise RuntimeError("no rallies found by either detector")
    ws.save_json(ws.segments_path,
                 [json.loads(s.model_dump_json()) for s in segments])
    return segments


def load_segments(ws: Workspace) -> list[Segment]:
    return [Segment.model_validate(s) for s in ws.load_json(ws.segments_path)]


# ---------------------------------------------------------------------------
# stage: evidence + fusion
# ---------------------------------------------------------------------------

def run_classification(ws: Workspace, cfg: PipelineConfig,
                       use_vlm: bool = True,
                       progress: Callable[[float], None] | None = None,
                       ) -> list[PointObservation]:
    meta = ws.load_meta()
    segments = load_segments(ws)
    motion = MotionTrack.load(str(ws.motion_path)) if ws.motion_path.exists() else None
    calib = (Calibration.model_validate_json(ws.calibration_path.read_text())
             if ws.calibration_path.exists() else None)

    vlm_client = None
    if use_vlm and cfg.vlm.enabled:
        vlm_client = VLMClient(cfg.vlm)
        _log(f"VLM judgments via {cfg.vlm.base_url} ({cfg.vlm.model})")

    mid_y = net_line_y(calib) if calib else None
    use_pose = pose_mod.pose_available() and mid_y is not None
    if use_pose:
        _log("pose signal available (mediapipe)")

    observations: list[PointObservation] = []
    for i, seg in enumerate(segments):
        feats = extract_features(seg, motion, cfg)

        p_near_last = 0.5
        pose_ev: Evidence | None = None
        if use_pose:
            vote = pose_mod.last_hitter_vote(meta.video_path, seg.t_end, mid_y)
            if vote is not None:
                p_near_last = vote.p_near_last_hitter
                pose_ev = Evidence(source="pose", joint={},
                                   detail=vote.detail)

        evidence = [heuristic_evidence(feats, p_near_last)]
        if pose_ev is not None:
            evidence.append(pose_ev)

        if vlm_client is not None:
            try:
                judgment = vlm_client.judge_segment(meta.video_path, seg)
                evidence.append(judgment_to_evidence(judgment, cfg.vlm.reliability))
            except Exception as exc:  # VLM down mid-run: degrade, don't die
                _log(f"  VLM failed on segment {seg.index}: {exc}")

        observations.append(fuse_evidence(seg, evidence, cfg.fusion, feats))
        if progress:
            progress((i + 1) / len(segments))

    if vlm_client is not None:
        vlm_client.close()

    ws.save_json(ws.points_path,
                 [json.loads(o.model_dump_json()) for o in observations])
    return observations


def load_observations(ws: Workspace) -> list[PointObservation]:
    return [PointObservation.model_validate(o) for o in ws.load_json(ws.points_path)]


# ---------------------------------------------------------------------------
# stage: decode
# ---------------------------------------------------------------------------

def load_corrections(ws: Workspace) -> dict[int, dict]:
    if not ws.corrections_path.exists():
        return {}
    raw = ws.load_json(ws.corrections_path)
    return {int(k): v for k, v in raw.items()}


def run_decode(ws: Workspace, cfg: PipelineConfig) -> list[PointDecision]:
    meta = ws.load_meta()
    observations = load_observations(ws)
    corrections = load_corrections(ws)

    emissions = []
    for obs in observations:
        corr = corrections.get(obs.segment.index)
        forced = None
        if corr:
            if corr.get("is_point") is False:
                forced = "null"
            elif corr.get("winner_side") in ("near", "far"):
                forced = corr["winner_side"]
        emissions.append(EmissionInput(
            p_winner_near=obs.p_winner_near,
            p_null=obs.p_null,
            gap_after=obs.segment.gap_after,
            server_side_probs=obs.server_side_probs or None,
            forced=forced,
        ))

    result = decode_match(
        emissions,
        best_of=meta.best_of,
        cfg=cfg.decode,
        known_game_scores=[tuple(g) for g in meta.known_game_scores]
        if meta.known_game_scores else None,
    )
    _log(f"decode: loglik={result.loglik:.1f} initial_server={result.initial_server.value} "
         f"final={result.final_state}")

    decisions: list[PointDecision] = []
    for obs, label, state, server, side, conf in zip(
            observations, result.labels, result.states, result.servers,
            result.winner_sides, result.confidences):
        corr = corrections.get(obs.segment.index, {})
        if label == "null":
            ending = pick_ending(obs, None)
            d = PointDecision(
                segment_index=obs.segment.index, is_point=False,
                ending=Ending(corr.get("ending", ending.value)),
                game_index=state.game_index,
                score_before=(state.score_a, state.score_b),
                games_before=(state.games_a, state.games_b),
                confidence=conf, verified=bool(corr))
        else:
            winner = Player(label)
            ending = Ending(corr["ending"]) if corr.get("ending") else \
                pick_ending(obs, side.value if side else None)
            is_ace = (ending is Ending.UNRETURNED
                      and obs.segment.est_strokes <= 2
                      and server is winner)  # a short receive winner is not an ace
            d = PointDecision(
                segment_index=obs.segment.index, is_point=True,
                winner=winner, winner_side=side, ending=ending,
                server=server, game_index=state.game_index,
                score_before=(state.score_a, state.score_b),
                games_before=(state.games_a, state.games_b),
                confidence=conf, verified=bool(corr), is_ace=is_ace)
        decisions.append(d)

    ws.save_json(ws.root / "decisions.json",
                 [json.loads(d.model_dump_json()) for d in decisions])
    ws.save_json(ws.root / "decode_meta.json", {
        "loglik": result.loglik,
        "initial_server": result.initial_server.value,
        "final_state": list(result.final_state),
    })
    return decisions


def load_decisions(ws: Workspace) -> list[PointDecision]:
    return [PointDecision.model_validate(d)
            for d in ws.load_json(ws.root / "decisions.json")]


# ---------------------------------------------------------------------------
# stage: analytics
# ---------------------------------------------------------------------------

def run_analytics(ws: Workspace) -> dict:
    meta = ws.load_meta()
    decisions = load_decisions(ws)
    segments = load_segments(ws)
    analytics = compute_analytics(decisions, segments, meta)
    ws.save_json(ws.analytics_path, analytics)
    return analytics


# ---------------------------------------------------------------------------
# full run
# ---------------------------------------------------------------------------

def run_all(match_dir: str, cfg: PipelineConfig, use_vlm: bool = True) -> dict:
    ws = Workspace(match_dir)
    run_segmentation(ws, cfg)
    run_classification(ws, cfg, use_vlm=use_vlm)
    run_decode(ws, cfg)
    return run_analytics(ws)
