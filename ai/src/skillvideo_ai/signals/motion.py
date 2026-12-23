"""Vertical motion signal from video frames, for compression measurement.

Dense optical flow between consecutive frames gives each pixel's motion.
The signal for a frame is the vertical flow of the moving pixels, weighted
by how much each pixel moves, so the rescuer's arms and the mannequin's
chest dominate and the static background is ignored. With the fixed,
side-on mount the capture station prescribes, this signal oscillates once
per compression.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

DEFAULT_MAX_WIDTH = 320
DEFAULT_MIN_MAGNITUDE_PX = 0.4
_MIN_MOVING_PIXELS = 25
_FARNEBACK = {
    "pyr_scale": 0.5,
    "levels": 3,
    "winsize": 15,
    "iterations": 3,
    "poly_n": 5,
    "poly_sigma": 1.2,
    "flags": 0,
}
_COLOUR_CHANNELS = 3


def _prepare(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Convert to grayscale and shrink to at most ``max_width`` pixels wide."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == _COLOUR_CHANNELS else frame
    height, width = gray.shape[:2]
    if width > max_width:
        scale = max_width / width
        gray = cv2.resize(gray, (max_width, max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    return gray


def vertical_motion_signal(
    frames: Iterable[tuple[float, np.ndarray]],
    *,
    max_width: int = DEFAULT_MAX_WIDTH,
    min_magnitude_px: float = DEFAULT_MIN_MAGNITUDE_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a vertical motion value for every frame after the first.

    Args:
        frames: ``(time_s, BGR or grayscale frame)`` pairs in time order.
        max_width: Frames are shrunk to this width before computing flow.
        min_magnitude_px: Pixels moving less than this are treated as static.

    Returns:
        ``(times_s, values)``; a frame with almost no motion gets 0.0.
    """
    previous: np.ndarray | None = None
    times: list[float] = []
    values: list[float] = []
    for time_s, frame in frames:
        current = _prepare(frame, max_width)
        if previous is not None and previous.shape == current.shape:
            flow = cv2.calcOpticalFlowFarneback(previous, current, None, **_FARNEBACK)
            dy = flow[..., 1]
            magnitude = np.hypot(flow[..., 0], dy)
            moving = magnitude > min_magnitude_px
            if int(np.count_nonzero(moving)) >= _MIN_MOVING_PIXELS:
                weights = magnitude[moving]
                value = float(np.sum(dy[moving] * weights) / np.sum(weights))
            else:
                value = 0.0
            times.append(float(time_s))
            values.append(value)
        previous = current
    return np.asarray(times, dtype=float), np.asarray(values, dtype=float)
