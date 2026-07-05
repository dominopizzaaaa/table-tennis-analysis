"""Qwen2.5-VL point-ending judgments via any OpenAI-compatible endpoint.

Runs against a locally hosted model (vLLM / SGLang / LMDeploy serve all
speak this protocol), so per-match marginal cost is electricity.  For each
candidate rally we send a few frames around the ending (plus a couple from
the start for the serve) and ask for a strict-JSON judgment.  Answers are
converted to soft evidence with a configurable reliability, so a wrong VLM
never overrules everything else.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
from dataclasses import dataclass

import httpx

from ..config import VLMConfig
from ..schema import Ending, Evidence, Segment

PROMPT = """You are analysing a table tennis rally filmed from behind one end of the table.
The player nearest the camera is "near"; the player at the other end is "far".
You are shown frames in time order: first {n_start} from the start of the rally (the serve), then {n_end} from the final seconds.

Answer STRICTLY as minified JSON, no prose, with these keys:
{{"winner":"near|far|unclear",
"how":"net|out|unreturned|serve_fault|let|not_a_point|unclear",
"last_hitter":"near|far|unclear",
"server":"near|far|unclear"}}

Definitions:
- "net": the last shot hit the net and failed to cross -> last hitter lost.
- "out": the last shot missed the table -> last hitter lost.
- "unreturned": a legal ball the opponent failed to return -> last hitter won.
- "serve_fault": the serve itself failed (net or off the table).
- "let": a serve clipped the net but landed legally; point replayed.
- "not_a_point": this clip is not actually a rally (warm-up, picking up the ball, towel break).
If you cannot tell, use "unclear" rather than guessing."""


@dataclass
class VLMJudgment:
    winner: str = "unclear"
    how: str = "unclear"
    last_hitter: str = "unclear"
    server: str = "unclear"
    raw: str = ""


def extract_frames_b64(video_path: str, times: list[float],
                       max_width: int = 640, quality: int = 80) -> list[str]:
    """Grab single frames as base64 JPEGs via ffmpeg."""
    frames = []
    for t in times:
        cmd = [
            "ffmpeg", "-v", "error", "-ss", f"{max(0.0, t):.3f}",
            "-i", str(video_path), "-frames:v", "1",
            "-vf", f"scale={max_width}:-2",
            "-q:v", str(max(2, int(31 - quality * 0.29))),
            "-f", "image2pipe", "-vcodec", "mjpeg", "-",
        ]
        out = subprocess.run(cmd, capture_output=True).stdout
        if out:
            frames.append(base64.b64encode(out).decode())
    return frames


def frame_times_for_segment(seg: Segment, cfg: VLMConfig) -> tuple[list[float], list[float]]:
    """(start_times, end_times) to sample for one rally."""
    t_last = seg.click_times[-1] if seg.click_times else seg.t_end
    t_first = seg.click_times[0] if seg.click_times else seg.t_start
    start = [t_first - 0.3 + i * 0.35 for i in range(cfg.also_start_frames)]
    w0 = max(seg.t_start, t_last - cfg.window_s + 0.2)
    w1 = min(seg.t_end, t_last + 0.9)
    n = max(2, cfg.n_frames)
    end = [w0 + (w1 - w0) * i / (n - 1) for i in range(n)]
    return start, end


def _parse_judgment(text: str) -> VLMJudgment:
    j = VLMJudgment(raw=text)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return j
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return j
    for key in ("winner", "how", "last_hitter", "server"):
        v = str(data.get(key, "unclear")).lower().strip()
        setattr(j, key, v)
    return j


class VLMClient:
    def __init__(self, cfg: VLMConfig):
        self.cfg = cfg
        self._client = httpx.Client(base_url=cfg.base_url, timeout=cfg.timeout_s,
                                    headers={"Authorization": f"Bearer {cfg.api_key}"})

    def close(self):
        self._client.close()

    def judge_segment(self, video_path: str, seg: Segment) -> VLMJudgment:
        start_t, end_t = frame_times_for_segment(seg, self.cfg)
        frames = extract_frames_b64(video_path, start_t + end_t)
        if not frames:
            return VLMJudgment(raw="<no frames>")
        content = [{"type": "text", "text": PROMPT.format(
            n_start=len(start_t), n_end=len(frames) - len(start_t))}]
        for b64 in frames:
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        resp = self._client.post("/chat/completions", json={
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 128,
            "temperature": 0.0,
        })
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return _parse_judgment(text)


_HOW_TO_ENDING = {
    "net": Ending.NET_ERROR,
    "out": Ending.OUT_ERROR,
    "unreturned": Ending.UNRETURNED,
    "serve_fault": Ending.SERVE_FAULT,
    "let": Ending.LET,
    "not_a_point": Ending.NOT_A_POINT,
}


def judgment_to_evidence(j: VLMJudgment, reliability: float) -> Evidence:
    """Convert a discrete VLM answer into calibrated soft evidence.

    ``reliability`` r: the named option gets weight r, the residue is
    spread over the alternatives.  "unclear" contributes nothing.
    """
    r = min(max(reliability, 0.34), 0.98)
    joint: dict[str, float] = {}

    if j.winner in ("near", "far"):
        other = "far" if j.winner == "near" else "near"
        ending = _HOW_TO_ENDING.get(j.how)
        if ending in (Ending.LET, Ending.NOT_A_POINT):
            ending = None  # winner + null is contradictory; trust winner
        if ending is not None:
            joint[f"{j.winner}:{ending.value}"] = r
            joint[f"{other}:{ending.value}"] = (1 - r) * 0.6
            joint["null:not_a_point"] = (1 - r) * 0.4
        else:
            joint[f"{j.winner}:unknown"] = r
            joint[f"{other}:unknown"] = (1 - r) * 0.6
            joint["null:not_a_point"] = (1 - r) * 0.4
    elif j.how in ("let", "not_a_point"):
        key = "null:let" if j.how == "let" else "null:not_a_point"
        joint[key] = r
        joint["near:unknown"] = (1 - r) / 2
        joint["far:unknown"] = (1 - r) / 2

    server_side: dict[str, float] = {}
    if j.server in ("near", "far"):
        # shrink hard: parity evidence is potent but brittle in the decoder
        p = 0.5 + (r - 0.5) * 0.6
        server_side = {j.server: p, ("far" if j.server == "near" else "near"): 1 - p}

    return Evidence(source="vlm", joint=joint, server_side=server_side,
                    detail={"winner": j.winner, "how": j.how,
                            "last_hitter": j.last_hitter, "server": j.server})
