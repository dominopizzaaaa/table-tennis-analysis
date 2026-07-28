"""Browser test for the verify UI's guided welcome tour.

Serves the real ``ttpa/web/verify.html`` with a small fake ``/api/state`` and
drives it in a headless Chromium via Playwright, asserting that:

* the tour auto-shows on first visit and each step spotlights a *visible*
  feature (so users can actually see what's being pointed at),
* the callout stays on-screen, keyboard navigation works, and review
  shortcuts are suppressed while the tour is open,
* completion is remembered (no auto-show on the next visit) yet the tour can
  be replayed from the Tour button,
* nothing throws an uncaught error during the whole flow.

The test is skipped cleanly when Playwright or the pre-installed Chromium
binary isn't available, so the rest of the suite is unaffected.
"""

from __future__ import annotations

import glob
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402

VERIFY_HTML = Path(__file__).resolve().parents[1] / "ttpa" / "web" / "verify.html"


def _find_chromium() -> str | None:
    for pat in (
        "/opt/pw-browsers/chromium-*/chrome-linux/chrome",
        "/opt/pw-browsers/chromium-*/chrome-linux/headless_shell",
    ):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return None


CHROME = _find_chromium()
pytestmark = pytest.mark.skipif(CHROME is None, reason="no pre-installed Chromium")

# A small but representative match: a confident+verified point, a couple of
# low-confidence ones (orange), and a "not a point" row (grey) — enough for
# every colour and column the tour talks about to actually appear.
FAKE_STATE = {
    "players": {"A": "Dom", "B": "Alex"},
    "match_score": {"A": 2, "B": 1},
    "points": [
        {"segment_index": 0, "is_point": True, "winner": "A", "winner_side": "near",
         "ending": "unreturned", "server": "A", "game_index": 0, "score_before": [0, 0],
         "confidence": 0.96, "verified": True, "is_ace": False, "est_strokes": 5,
         "t_start": 12.3, "t_end": 18.1},
        {"segment_index": 1, "is_point": True, "winner": "B", "winner_side": "far",
         "ending": "net_error", "server": "A", "game_index": 0, "score_before": [1, 0],
         "confidence": 0.61, "verified": False, "is_ace": False, "est_strokes": 8,
         "t_start": 20.0, "t_end": 27.4},
        {"segment_index": 2, "is_point": False, "winner": None, "winner_side": None,
         "ending": "not_a_point", "server": None, "game_index": 0, "score_before": [1, 1],
         "confidence": 0.52, "verified": False, "is_ace": False, "est_strokes": 0,
         "t_start": 28.0, "t_end": 29.2},
        {"segment_index": 3, "is_point": True, "winner": "A", "winner_side": "near",
         "ending": "out_error", "server": "B", "game_index": 0, "score_before": [1, 1],
         "confidence": 0.68, "verified": False, "is_ace": False, "est_strokes": 3,
         "t_start": 31.0, "t_end": 36.0},
        {"segment_index": 4, "is_point": True, "winner": "A", "winner_side": "near",
         "ending": "serve_fault", "server": "A", "game_index": 0, "score_before": [2, 1],
         "confidence": 0.9, "verified": False, "is_ace": True, "est_strokes": 1,
         "t_start": 38.0, "t_end": 40.0},
    ],
}


class _Server:
    """Serves verify.html + a fake API, counting correction POSTs."""

    def __init__(self):
        html = VERIFY_HTML.read_text()
        state = json.dumps(FAKE_STATE).encode()
        self.post_points = 0
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_GET(self):
                path = urlparse(self.path).path
                if path in ("/", "/index.html", "/verify.html"):
                    self._send(200, html.encode(), "text/html; charset=utf-8")
                elif path == "/api/state":
                    self._send(200, state, "application/json")
                elif path.startswith("/clips/"):
                    self._send(200, b"", "video/mp4")
                else:
                    self._send(404, b"nope", "text/plain")

            def do_POST(self):
                path = urlparse(self.path).path
                ln = int(self.headers.get("Content-Length", 0) or 0)
                if ln:
                    self.rfile.read(ln)
                if path.startswith("/api/points/"):
                    server.post_points += 1
                self._send(200, b'{"ok":true}', "application/json")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()


# ---- helpers ---------------------------------------------------------------

NO_ANIM = "#tour-spot{transition:none!important}#tour-pop{animation:none!important}"


def _wait_ready(page):
    """Wait until the app has loaded data and the tour object exists."""
    page.wait_for_function("() => document.getElementById('scoreline').textContent.trim().length > 0")
    page.wait_for_function("() => !!window.ttpaTour")
    page.add_style_tag(content=NO_ANIM)


def _tour_active(page):
    return page.evaluate("() => window.ttpaTour.active")


def _box_visible_in_viewport(page, box):
    vw = page.viewport_size["width"]
    vh = page.viewport_size["height"]
    return (box is not None and box["width"] > 0 and box["height"] > 0
            and box["x"] >= -1 and box["y"] >= -1
            and box["x"] + box["width"] <= vw + 1
            and box["y"] + box["height"] <= vh + 1)


def _overlap(a, b):
    ix = max(0, min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"]))
    iy = max(0, min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]))
    return ix * iy


# ---- the test --------------------------------------------------------------

def test_welcome_tour(tmp_path):
    shots = tmp_path / "shots"
    shots.mkdir()
    console_errors, page_errors = [], []
    benign = ("clips", "media", "video", "failed to load resource",
              "play()", "the element has no supported sources", "net::err")

    with _Server() as srv, sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1320, "height": 860})

        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("console", lambda m: console_errors.append(m.text)
                if m.type == "error" and not any(b in m.text.lower() for b in benign) else None)

        # ---- first visit: the tour must auto-open -------------------------
        page.goto(srv.url)
        _wait_ready(page)
        page.wait_for_function("() => window.ttpaTour.active === true", timeout=5000)
        assert page.locator("#tour-pop").is_visible()
        assert "Welcome" in page.locator("#t-title").inner_text()

        n = page.evaluate("() => window.ttpaTour.count")
        assert n >= 8, f"expected a detailed tour, only {n} steps"

        # ---- walk every step, asserting the feature is genuinely visible ---
        seen_targets = []
        for i in range(n):
            assert _tour_active(page)
            step_txt = page.locator("#t-step").inner_text()
            assert step_txt == f"Step {i + 1} of {n}", step_txt
            assert page.locator("#t-title").inner_text().strip()
            assert page.locator("#t-text").inner_text().strip()

            pop_box = page.locator("#tour-pop").bounding_box()
            assert _box_visible_in_viewport(page, pop_box), f"callout off-screen at step {i + 1}"

            target = page.get_attribute("#tour-spot", "data-target")
            if target:
                seen_targets.append(target)
                el = page.locator(target).first
                assert el.is_visible(), f"target {target} not visible (step {i + 1})"
                el_box = el.bounding_box()
                assert _box_visible_in_viewport(page, el_box), f"{target} out of view (step {i + 1})"
                spot_box = page.locator("#tour-spot").bounding_box()
                # the spotlight must actually sit over the feature it points at
                assert _overlap(spot_box, el_box) >= 0.6 * el_box["width"] * el_box["height"], \
                    f"spotlight doesn't cover {target} (step {i + 1})"
                # ...and the callout must not bury the very thing it's describing
                assert _overlap(pop_box, el_box) <= 0.35 * el_box["width"] * el_box["height"], \
                    f"callout covers {target} (step {i + 1})"

            page.screenshot(path=str(shots / f"step-{i + 1:02d}.png"))
            if i < n - 1:
                page.locator("#t-next").click()

        # every key feature the copy references should have been spotlighted
        for must in ("#scoreline", "#sortmode", "#player", "#redecode", "#recompute", "#tbl thead tr"):
            assert must in seen_targets, f"tour never highlighted {must}"

        # ---- review shortcuts are suppressed while the tour is open -------
        page.keyboard.press("q")
        page.keyboard.press("w")
        page.wait_for_timeout(150)
        assert srv.post_points == 0, "a review shortcut leaked through the tour"

        # ---- keyboard navigation ------------------------------------------
        page.locator("#t-back").click()  # off the last step
        assert not _tour_active(page) or "Finish" not in page.locator("#t-next").inner_text()
        page.keyboard.press("ArrowLeft")
        idx_after_back = page.evaluate("() => window.ttpaTour.index")
        page.keyboard.press("ArrowRight")
        assert page.evaluate("() => window.ttpaTour.index") == idx_after_back + 1

        # ---- Escape closes it and completion is remembered ----------------
        page.keyboard.press("Escape")
        assert not _tour_active(page)
        assert page.evaluate("() => localStorage.getItem('ttpa.tour.v1')") == "done"

        # ---- second visit: no auto-show, but replayable -------------------
        page.goto(srv.url)
        _wait_ready(page)
        page.wait_for_timeout(300)
        assert not _tour_active(page), "tour re-opened on a return visit"
        assert not page.locator("#tour-pop").is_visible()

        page.locator("#tourbtn").click()
        assert _tour_active(page)
        assert page.evaluate("() => window.ttpaTour.index") == 0
        assert "Welcome" in page.locator("#t-title").inner_text()

        browser.close()

    assert page_errors == [], f"uncaught JS errors: {page_errors}"
    assert console_errors == [], f"console errors: {console_errors}"
