"""Table geometry: 4 corner clicks -> homography -> analysis regions.

The user clicks the 4 table corners in the order far-left, far-right,
near-right, near-left (as seen from the camera behind the near end).
We fit a homography from image pixels to the table plane in metres
(table is 2.74 x 1.525 m, net across the middle), then project a handful
of semantically meaningful zones back into image space:

* ``table``        — the whole playing surface
* ``near_half`` / ``far_half``
* ``net_band``     — a thin strip straddling the net, extended upward,
                     where a netted ball produces a tell-tale motion blip
* ``beyond_far``   — floor/apron zone past the far endline (ball out long
                     off the near player's racket)
* ``beyond_near``  — same past the near endline (out long off the far
                     player); often partially out of frame, that's fine
"""

from __future__ import annotations

import numpy as np
import cv2

from ..schema import Calibration

TABLE_LEN = 2.74     # metres, y axis: 0 at near endline, TABLE_LEN at far
TABLE_WID = 1.525    # metres, x axis: 0 at left edge (camera view)
NET_Y = TABLE_LEN / 2

# table-plane rectangles for each region: (x0, y0, x1, y1)
_PLANE_REGIONS = {
    "table":       (0.0, 0.0, TABLE_WID, TABLE_LEN),
    "near_half":   (0.0, 0.0, TABLE_WID, NET_Y),
    "far_half":    (0.0, NET_Y, TABLE_WID, TABLE_LEN),
    "net_band":    (-0.10, NET_Y - 0.12, TABLE_WID + 0.10, NET_Y + 0.12),
    "beyond_far":  (-0.30, TABLE_LEN + 0.02, TABLE_WID + 0.30, TABLE_LEN + 0.85),
    "beyond_near": (-0.30, -0.85, TABLE_WID + 0.30, -0.02),
    # where the players stand: drives the audio-free rally detector
    "near_player_zone": (-0.45, -2.3, TABLE_WID + 0.45, -0.05),
    "far_player_zone":  (-0.45, TABLE_LEN + 0.05, TABLE_WID + 0.45, TABLE_LEN + 2.3),
}


def _plane_to_image(h_inv: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(-1, 1, 2).astype(np.float32)
    return cv2.perspectiveTransform(pts, h_inv).reshape(-1, 2)


def build_calibration(corners: list[tuple[float, float]],
                      image_width: int, image_height: int,
                      frame_time: float = 0.0,
                      net_band_raise_frac: float = 0.35) -> Calibration:
    """``corners``: far-left, far-right, near-right, near-left in image px."""
    if len(corners) != 4:
        raise ValueError("need exactly 4 corners: far-left, far-right, near-right, near-left")
    img_pts = np.array(corners, dtype=np.float32)
    plane_pts = np.array([
        [0.0, TABLE_LEN],        # far-left
        [TABLE_WID, TABLE_LEN],  # far-right
        [TABLE_WID, 0.0],        # near-right
        [0.0, 0.0],              # near-left
    ], dtype=np.float32)
    h = cv2.getPerspectiveTransform(img_pts, plane_pts)   # image -> plane
    h_inv = np.linalg.inv(h)

    quad_h = float(np.abs(img_pts[:, 1].max() - img_pts[:, 1].min()))

    regions: dict[str, list[tuple[float, float]]] = {}
    for name, (x0, y0, x1, y1) in _PLANE_REGIONS.items():
        rect = np.array([[x0, y1], [x1, y1], [x1, y0], [x0, y0]], dtype=np.float32)
        img = _plane_to_image(h_inv, rect)
        if name == "net_band":
            # the net sticks UP from the surface; extend the band upward in
            # image space so a ball clipping the net cord is captured
            raise_px = net_band_raise_frac * quad_h * 0.5
            ys = img[:, 1]
            top2 = np.argsort(ys)[:2]
            img[top2, 1] -= raise_px
        img[:, 0] = np.clip(img[:, 0], 0, image_width - 1)
        img[:, 1] = np.clip(img[:, 1], 0, image_height - 1)
        poly = [(float(x), float(y)) for x, y in img]
        # drop degenerate polygons (fully clipped out of frame)
        xs = {round(p[0], 1) for p in poly}
        ys = {round(p[1], 1) for p in poly}
        if len(xs) < 2 or len(ys) < 2:
            continue
        regions[name] = poly

    return Calibration(
        image_width=image_width,
        image_height=image_height,
        corners=[(float(x), float(y)) for x, y in corners],
        homography=[[float(v) for v in row] for row in h],
        regions=regions,
        frame_time=frame_time,
    )


def net_line_y(calib: Calibration) -> float:
    """Image-space y of the net midline (for pose near/far split)."""
    h_inv = np.linalg.inv(np.array(calib.homography, dtype=np.float64))
    pt = _plane_to_image(h_inv.astype(np.float32),
                         np.array([[TABLE_WID / 2, NET_Y]], dtype=np.float32))
    return float(pt[0, 1])
