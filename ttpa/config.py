"""Pipeline configuration with documented defaults.

Every threshold that matters lives here so a deployment can tune per-venue
(e.g. noisy halls need a higher click threshold) by shipping a JSON overlay.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AudioConfig:
    sample_rate: int = 32000        # enough headroom for 1-10 kHz clicks
    n_fft: int = 1024
    hop: int = 256
    band_low_hz: float = 1200.0     # ball contacts live roughly in 1.2-9 kHz
    band_high_hz: float = 9000.0
    peak_min_separation_s: float = 0.055   # two contacts can't be closer
    peak_threshold_sigmas: float = 3.0     # robust z-score threshold on flux
    smoothing_median_s: float = 1.0        # local-noise-floor window


@dataclass
class MotionConfig:
    analysis_fps: float = 15.0      # frame-diff sampling rate
    analysis_width: int = 480       # frames downscaled to this width
    diff_blur: int = 5              # gaussian blur kernel before diff


@dataclass
class SegmentConfig:
    max_click_gap_s: float = 1.8    # silence longer than this splits rallies
    min_clicks: int = 3             # serve+bounce+bounce at minimum
    min_duration_s: float = 0.6
    max_duration_s: float = 90.0
    pre_roll_s: float = 1.0         # padding added around the click span
    post_roll_s: float = 1.2
    motion_gate: bool = True        # require table motion during the rally
    motion_gate_quantile: float = 0.55  # rally table-motion must exceed this
                                        # quantile of the whole-video signal
    # --- audio-free (visual) rally detection --------------------------------
    use_visual: bool = True         # run the player-engagement detector when
                                    # player zones are calibrated
    visual_on_z: float = 1.8        # engagement z-score to open a rally
    visual_off_z: float = 0.7       # hysteresis: close below this
    visual_close_gap_s: float = 2.0 # bridge short lulls inside a rally
    visual_min_duration_s: float = 1.5
    visual_baseline_s: float = 30.0 # rolling background window per zone
    visual_seconds_per_stroke: float = 1.4  # stroke estimate from duration


@dataclass
class VLMConfig:
    enabled: bool = True
    base_url: str = "http://localhost:8000/v1"
    model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    api_key: str = "EMPTY"
    n_frames: int = 8               # frames sampled from the ending window
    window_s: float = 3.0           # look at the last N seconds of the rally
    also_start_frames: int = 2      # frames from rally start (who served)
    max_concurrency: int = 2
    timeout_s: float = 120.0
    reliability: float = 0.75       # P(VLM label correct | it answered)


@dataclass
class FusionConfig:
    w_heuristic: float = 1.0
    w_vlm: float = 1.4
    w_pose: float = 0.6
    null_prior: float = 0.06        # base P(segment is not a scoring point)
    temperature: float = 1.0


@dataclass
class DecodeConfig:
    max_game_points: int = 40       # deuce cap so the lattice stays bounded
    game_gap_threshold_s: float = 40.0  # gaps longer than this suggest a game break
    game_gap_bonus: float = 2.5     # log-space bonus for boundary at a long gap
    game_no_gap_penalty: float = 2.0    # penalty for boundary without a gap
    server_evidence_weight: float = 0.8
    null_floor: float = 0.01        # never let P(null) hit exactly 0
    # Terminal priors: recordings almost always run to the end of the match,
    # so final states where the match (or at least a game) just completed are
    # strongly preferred over an inexplicably unfinished game.
    end_match_bonus: float = 4.0
    end_game_bonus: float = 2.0


@dataclass
class ServeConfig:
    """Pattern of a legal serve in the click train: hit, own-side bounce,
    far-side bounce inside ~0.1-0.7 s windows."""
    max_hit_to_bounce_s: float = 0.45
    max_bounce_to_bounce_s: float = 0.9


@dataclass
class PipelineConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    serve: ServeConfig = field(default_factory=ServeConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "PipelineConfig":
        cfg = cls()
        if path is not None and Path(path).exists():
            overlay = json.loads(Path(path).read_text())
            for section, values in overlay.items():
                sub = getattr(cfg, section, None)
                if sub is None or not isinstance(values, dict):
                    continue
                for k, v in values.items():
                    if hasattr(sub, k):
                        setattr(sub, k, v)
        return cfg

    def dump(self) -> dict:
        return dataclasses.asdict(self)
