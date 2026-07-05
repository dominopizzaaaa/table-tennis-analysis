"""End-to-end pipeline test on a synthetic video.

We render a crude behind-the-table scene (table trapezoid + a moving blob
during rallies), synthesise click audio for a known 11-point game plus one
spurious segment, then run ingest -> headless calibration -> segmentation
-> classification (no VLM) -> decode -> analytics -> report, and exercise
the verification server's correction/redecode API.
"""

import json
import subprocess

import numpy as np
import pytest

from ttpa.config import PipelineConfig
from ttpa.schema import Workspace

FPS = 15
W, H = 480, 270
SR = 32000
CORNERS = [(150, 80), (330, 80), (420, 220), (60, 220)]  # FL, FR, NR, NL


def _make_rallies():
    """5 rallies ~8s apart, alternating winners; last one spurious-ish."""
    rallies = []
    t = 4.0
    for r in range(6):
        n_clicks = 6 if r < 5 else 2
        clicks = [t + i * 0.45 for i in range(n_clicks)]
        rallies.append(clicks)
        t = clicks[-1] + 8.0
    return rallies, t + 4.0


def _render_video(path, rallies, duration):
    n_frames = int(duration * FPS)
    active = np.zeros(n_frames, dtype=bool)
    for clicks in rallies:
        a = int((clicks[0] - 0.3) * FPS)
        b = int((clicks[-1] + 0.3) * FPS)
        active[max(0, a):min(n_frames, b)] = True

    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
           str(path)]
    import cv2
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    base = np.full((H, W, 3), 40, dtype=np.uint8)
    cv2.fillPoly(base, [np.array(CORNERS, dtype=np.int32)], (160, 90, 30))
    for i in range(n_frames):
        frame = base.copy()
        if active[i]:
            # blob shuttling between halves inside the table quad
            phase = (i % 20) / 20.0
            x = int(190 + 100 * phase)
            y = int(100 + 90 * phase)
            cv2.circle(frame, (x, y), 6, (250, 250, 250), -1)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0


def _render_audio(path, rallies, duration):
    rng = np.random.default_rng(0)
    y = (rng.standard_normal(int(duration * SR)) * 0.01).astype(np.float32)
    t = np.arange(int(0.008 * SR)) / SR
    burst = ((np.sin(2 * np.pi * 4200 * t) + 0.5 * np.sin(2 * np.pi * 6800 * t))
             * np.exp(-t * 600) * 0.8).astype(np.float32)
    for clicks in rallies:
        for ct in clicks:
            i = int(ct * SR)
            y[i:i + len(burst)] += burst[:max(0, len(y) - i)]
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()
    subprocess.run(["ffmpeg", "-v", "error", "-y",
                    "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    str(path)], input=pcm, check=True)


@pytest.fixture(scope="module")
def match_ws(tmp_path_factory):
    root = tmp_path_factory.mktemp("match")
    rallies, duration = _make_rallies()
    vid = root / "silent.mp4"
    wav = root / "audio.wav"
    _render_video(vid, rallies, duration)
    _render_audio(wav, rallies, duration)
    full = root / "match.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(vid),
                    "-i", str(wav), "-c:v", "copy", "-c:a", "aac",
                    "-shortest", str(full)], check=True)

    from ttpa.io.ingest import ingest
    from ttpa.calibrate.regions import build_calibration
    match_dir = root / "ws"
    ingest(str(full), str(match_dir), player_near="Dom", player_far="Alex")
    ws = Workspace(match_dir)
    meta = ws.load_meta()
    calib = build_calibration(CORNERS, meta.width, meta.height)
    ws.calibration_path.write_text(calib.model_dump_json(indent=2))
    return ws


def test_pipeline_end_to_end(match_ws):
    from ttpa.pipeline import (load_decisions, run_analytics,
                               run_classification, run_decode,
                               run_segmentation)
    cfg = PipelineConfig()
    segs = run_segmentation(match_ws, cfg)
    assert 5 <= len(segs) <= 8, f"expected ~6 segments, got {len(segs)}"
    # the 5 real rallies carry 6 clicks each (codec transients can add a
    # stray detection or a double-peak, so bounds not exact counts)
    full = [s for s in segs if len(s.click_times) >= 5]
    assert 4 <= len(full) <= 6

    run_classification(match_ws, cfg, use_vlm=False)
    decisions = run_decode(match_ws, cfg)
    assert len(decisions) == len(segs)
    analytics = run_analytics(match_ws)
    assert analytics["total_points"] >= 4
    assert match_ws.analytics_path.exists()

    from ttpa.analytics.report import render_report
    html = render_report(analytics)
    match_ws.report_path.write_text(html)
    assert "Dom" in html


def test_verify_server_roundtrip(match_ws):
    from fastapi.testclient import TestClient
    from ttpa.verify.server import create_app

    app = create_app(str(match_ws.root))
    client = TestClient(app)

    state = client.get("/api/state").json()
    assert state["players"] == {"A": "Dom", "B": "Alex"}
    assert len(state["points"]) >= 5

    # correct the first point to "far won by out error", then re-decode
    first = state["points"][0]["segment_index"]
    r = client.post(f"/api/points/{first}",
                    json={"winner_side": "far", "ending": "out_error"})
    assert r.status_code == 200
    r = client.post("/api/redecode")
    assert r.status_code == 200

    state2 = client.get("/api/state").json()
    p0 = next(p for p in state2["points"] if p["segment_index"] == first)
    assert p0["verified"] is True
    assert p0["winner_side"] == "far"
    assert p0["ending"] == "out_error"

    # clip generation on demand
    r = client.get(f"/clips/{first}")
    assert r.status_code == 200
    assert r.headers["content-type"] == "video/mp4"


def test_calibration_server(match_ws):
    from fastapi.testclient import TestClient
    from ttpa.calibrate.tool import create_app

    app = create_app(str(match_ws.root))
    client = TestClient(app)
    assert client.get("/").status_code == 200
    r = client.get("/frame.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    r = client.post("/preview", json={"corners": CORNERS})
    assert "table" in r.json()["regions"]
