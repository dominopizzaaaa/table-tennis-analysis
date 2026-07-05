"""Ball-contact click detection from the sound track.

Racket impacts and table bounces are short broadband transients with most
energy between ~1.2 and ~9 kHz — well separated from speech, shoe squeaks
and hall rumble.  We compute band-limited spectral flux (half-wave-rectified
frame-to-frame increase in magnitude), normalise it against a rolling local
noise floor, and peak-pick.

numpy-only DSP: no librosa/scipy dependency.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np

from ..config import AudioConfig


@dataclass
class ClickTrack:
    times: np.ndarray       # seconds
    strengths: np.ndarray   # robust z-scores of the flux peaks
    duration: float


def load_audio(video_path: str, sample_rate: int = 32000) -> np.ndarray:
    """Decode the video's audio to float32 mono via ffmpeg."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-map", "a:0", "-ac", "1", "-ar", str(sample_rate),
        "-f", "f32le", "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def _stft_mag(y: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Magnitude STFT, frames x bins, hann window."""
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    n_frames = 1 + (len(y) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = y[idx] * np.hanning(n_fft)[None, :]
    return np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)


def _rolling_median(x: np.ndarray, win: int) -> np.ndarray:
    """Median filter via strided windows (win forced odd)."""
    win = max(3, win | 1)
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    sw = np.lib.stride_tricks.sliding_window_view(xp, win)
    return np.median(sw, axis=1)


def detect_clicks(y: np.ndarray, cfg: AudioConfig | None = None) -> ClickTrack:
    cfg = cfg or AudioConfig()
    sr = cfg.sample_rate
    duration = len(y) / sr
    if len(y) < cfg.n_fft * 2:
        return ClickTrack(np.array([]), np.array([]), duration)

    mag = _stft_mag(y, cfg.n_fft, cfg.hop)
    freqs = np.fft.rfftfreq(cfg.n_fft, 1.0 / sr)
    band = (freqs >= cfg.band_low_hz) & (freqs <= cfg.band_high_hz)

    # half-wave rectified spectral flux inside the click band
    d = np.diff(mag[:, band], axis=0)
    flux = np.maximum(d, 0.0).sum(axis=1)
    flux = np.concatenate([[0.0], flux])

    # robust normalisation against a rolling noise floor
    frame_rate = sr / cfg.hop
    med_win = int(cfg.smoothing_median_s * frame_rate)
    floor = _rolling_median(flux, med_win)
    resid = flux - floor
    mad = np.median(np.abs(resid - np.median(resid))) + 1e-9
    z = resid / (1.4826 * mad)

    # peak picking with a minimum separation
    min_sep = max(1, int(cfg.peak_min_separation_s * frame_rate))
    thr = cfg.peak_threshold_sigmas
    candidates = np.where(z > thr)[0]
    peaks: list[int] = []
    for i in candidates:
        if 0 < i < len(z) - 1 and z[i] >= z[i - 1] and z[i] >= z[i + 1]:
            if peaks and i - peaks[-1] < min_sep:
                if z[i] > z[peaks[-1]]:
                    peaks[-1] = i
            else:
                peaks.append(i)

    idx = np.array(peaks, dtype=int)
    times = idx * cfg.hop / sr
    return ClickTrack(times=times, strengths=z[idx] if len(idx) else np.array([]),
                      duration=duration)
