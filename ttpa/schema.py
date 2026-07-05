"""Core data models.

Conventions
-----------
* ``near`` / ``far`` refer to camera-frame sides (camera is behind the near
  end of the table).  These flip meaning whenever players change ends.
* Player ``A`` is defined as the player standing at the NEAR end in game 1;
  player ``B`` starts at the far end.  The decoder tracks the end-swap rules
  so every point's near/far evidence is mapped to A/B automatically.
* All times are seconds from the start of the source video.
"""

from __future__ import annotations

import enum
import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class Side(str, enum.Enum):
    """Camera-frame side."""

    NEAR = "near"
    FAR = "far"

    @property
    def other(self) -> "Side":
        return Side.FAR if self is Side.NEAR else Side.NEAR


class Player(str, enum.Enum):
    A = "A"  # near end in game 1
    B = "B"

    @property
    def other(self) -> "Player":
        return Player.B if self is Player.A else Player.A


class Ending(str, enum.Enum):
    """How a point ended.  The *actor* is always the last hitter."""

    NET_ERROR = "net_error"        # last shot into the net -> actor loses
    OUT_ERROR = "out_error"        # last shot off the table -> actor loses
    UNRETURNED = "unreturned"      # good ball not returned -> actor wins
    SERVE_FAULT = "serve_fault"    # serve into net / off table -> server loses
    LET = "let"                    # replayed point (no score)
    NOT_A_POINT = "not_a_point"    # spurious segment (warm-up, towel, noise)
    UNKNOWN = "unknown"

    @property
    def scores(self) -> bool:
        return self not in (Ending.LET, Ending.NOT_A_POINT)


#: Endings where the last hitter WINS the point.
WINNING_ENDINGS = frozenset({Ending.UNRETURNED})
#: Endings where the last hitter LOSES the point.
LOSING_ENDINGS = frozenset({Ending.NET_ERROR, Ending.OUT_ERROR, Ending.SERVE_FAULT})


class Segment(BaseModel):
    """A candidate rally found by segmentation (may or may not be a point)."""

    index: int
    t_start: float
    t_end: float
    click_times: list[float] = Field(default_factory=list)
    click_strengths: list[float] = Field(default_factory=list)
    est_strokes: int = 0
    is_point_score: float = 1.0     # 0..1 heuristic that this is a scoring rally
    gap_after: float = 0.0          # seconds of silence until the next segment

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


class Evidence(BaseModel):
    """Per-signal soft votes for one segment, all in camera-frame terms.

    ``joint`` maps ``"<winner_side>:<ending>"`` (e.g. ``"near:out_error"``)
    plus the special keys ``"null:let"`` / ``"null:not_a_point"`` to
    unnormalised likelihoods.  A missing signal simply contributes nothing.
    """

    source: str                     # "heuristic" | "vlm" | "pose"
    joint: dict[str, float] = Field(default_factory=dict)
    server_side: dict[str, float] = Field(default_factory=dict)  # {"near": p, "far": p}
    weight: float = 1.0
    detail: dict = Field(default_factory=dict)


class PointObservation(BaseModel):
    """Fused, decoder-ready observation for one segment."""

    segment: Segment
    evidence: list[Evidence] = Field(default_factory=list)
    # Fused outputs (camera frame):
    p_winner_near: float = 0.5      # P(near side won | it was a point)
    p_null: float = 0.05            # P(segment is not a scoring point)
    ending_probs: dict[str, float] = Field(default_factory=dict)  # over Ending values
    server_side_probs: dict[str, float] = Field(default_factory=dict)
    features: dict = Field(default_factory=dict)


class PointDecision(BaseModel):
    """Decoded / verified outcome for one segment."""

    segment_index: int
    is_point: bool = True
    winner: Optional[Player] = None
    winner_side: Optional[Side] = None      # camera-frame side that won
    ending: Ending = Ending.UNKNOWN
    server: Optional[Player] = None
    game_index: int = 0                     # 0-based
    score_before: tuple[int, int] = (0, 0)  # (A, B) in the current game
    games_before: tuple[int, int] = (0, 0)
    confidence: float = 0.0                 # posterior of the decoded label
    verified: bool = False
    is_ace: bool = False                    # unreturned serve


class Calibration(BaseModel):
    """Table geometry in image space plus derived analysis regions."""

    image_width: int
    image_height: int
    # Corner order: far-left, far-right, near-right, near-left (image px).
    corners: list[tuple[float, float]]
    homography: list[list[float]] = Field(default_factory=list)  # image -> table plane (m)
    regions: dict[str, list[tuple[float, float]]] = Field(default_factory=dict)
    frame_time: float = 0.0


class MatchMeta(BaseModel):
    match_id: str
    video_path: str
    fps: float = 30.0
    duration: float = 0.0
    width: int = 0
    height: int = 0
    player_near: str = "Player A"   # display name of near player in game 1
    player_far: str = "Player B"
    best_of: int = 5
    known_game_scores: Optional[list[tuple[int, int]]] = None  # (A,B) per game, optional
    notes: str = ""


class MatchState(BaseModel):
    """Everything we know about a match; persisted as JSON in the workspace."""

    meta: MatchMeta
    calibration: Optional[Calibration] = None
    segments: list[Segment] = Field(default_factory=list)
    observations: list[PointObservation] = Field(default_factory=list)
    decisions: list[PointDecision] = Field(default_factory=list)
    decode_loglik: float = 0.0
    initial_server: Optional[Player] = None
    analytics: dict = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Workspace helpers
# ---------------------------------------------------------------------------

class Workspace:
    """Filesystem layout for one match."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    @property
    def meta_path(self) -> Path: return self.root / "meta.json"
    @property
    def audio_path(self) -> Path: return self.root / "audio.wav"
    @property
    def calibration_path(self) -> Path: return self.root / "calibration.json"
    @property
    def motion_path(self) -> Path: return self.root / "motion.npz"
    @property
    def segments_path(self) -> Path: return self.root / "segments.json"
    @property
    def points_path(self) -> Path: return self.root / "points.json"
    @property
    def corrections_path(self) -> Path: return self.root / "corrections.json"
    @property
    def analytics_path(self) -> Path: return self.root / "analytics.json"
    @property
    def report_path(self) -> Path: return self.root / "report.html"
    @property
    def clips_dir(self) -> Path: return self.root / "clips"

    def ensure(self) -> "Workspace":
        self.root.mkdir(parents=True, exist_ok=True)
        return self

    # -- meta ---------------------------------------------------------------
    def save_meta(self, meta: MatchMeta) -> None:
        self.meta_path.write_text(meta.model_dump_json(indent=2))

    def load_meta(self) -> MatchMeta:
        return MatchMeta.model_validate_json(self.meta_path.read_text())

    # -- generic json blobs ------------------------------------------------------
    def save_json(self, path: Path, obj) -> None:
        path.write_text(json.dumps(obj, indent=2, default=str))

    def load_json(self, path: Path):
        return json.loads(path.read_text())
