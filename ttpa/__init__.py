"""ttpa — Table Tennis Point Analytics.

Automated point-by-point match analytics from a single behind-the-table
video.  The point (not the stroke) is the atomic unit: noisy per-point
outcome guesses from several cheap detectors are fused and then decoded
against the rules of the sport, which act as an error-correcting code.
"""

__version__ = "0.1.0"
