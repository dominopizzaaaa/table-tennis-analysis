import numpy as np

from ttpa.calibrate.regions import build_calibration, net_line_y


def _trapezoid_calib():
    """A plausible behind-the-table view: near edge wide, far edge narrow."""
    corners = [(560, 380), (1360, 380), (1650, 900), (270, 900)]
    return build_calibration(corners, 1920, 1080)


def test_regions_present():
    calib = _trapezoid_calib()
    for name in ("table", "near_half", "far_half", "net_band",
                 "beyond_far", "beyond_near"):
        assert name in calib.regions, name


def test_net_band_sits_between_halves():
    calib = _trapezoid_calib()
    net_y = net_line_y(calib)
    far_ys = [y for _, y in calib.regions["far_half"]]
    near_ys = [y for _, y in calib.regions["near_half"]]
    assert min(near_ys) <= net_y <= max(near_ys) + 1
    assert min(far_ys) - 1 <= net_y <= max(far_ys)


def test_beyond_far_is_above_table_in_image():
    calib = _trapezoid_calib()
    table_top = min(y for _, y in calib.regions["table"])
    beyond_far_center = np.mean([y for _, y in calib.regions["beyond_far"]])
    assert beyond_far_center < table_top + 5


def test_homography_maps_corners_to_table_plane():
    import cv2
    calib = _trapezoid_calib()
    h = np.array(calib.homography, dtype=np.float32)
    pts = np.array(calib.corners, dtype=np.float32).reshape(-1, 1, 2)
    plane = cv2.perspectiveTransform(pts, h).reshape(-1, 2)
    expect = np.array([[0, 2.74], [1.525, 2.74], [1.525, 0], [0, 0]])
    assert np.allclose(plane, expect, atol=1e-3)
