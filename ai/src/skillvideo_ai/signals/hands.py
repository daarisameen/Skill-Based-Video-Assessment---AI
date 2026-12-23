"""Optional hand detection with MediaPipe's Hand Landmarker.

MediaPipe is an optional extra (``uv sync --extra clinical-skills-vision``)
and needs the ``hand_landmarker.task`` model file configured in
``CLINICAL_SKILLS_HAND_MODEL_PATH``. Without either, :func:`hand_detector`
returns None and the quality gate reports hands-in-frame as "not measured";
the vision passes still mark off-camera actions "not assessable".
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from loguru import logger


class HandDetector(Protocol):
    def hand_points(self, frame: np.ndarray) -> list[tuple[str, tuple[float, float]]]:
        """``(label, (x_px, y_px))`` for each visible hand in a BGR frame; the point is the hand's centre."""
        ...


class MediaPipeHandDetector:
    """Wraps MediaPipe Tasks' HandLandmarker in image mode."""

    def __init__(self, model_path: Path) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        options = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path)), num_hands=2)
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def hand_points(self, frame: np.ndarray) -> list[tuple[str, tuple[float, float]]]:
        """Detect hands in one frame; labels are MediaPipe's handedness, or ``hand<n>``."""
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        points: list[tuple[str, tuple[float, float]]] = []
        for index, landmarks in enumerate(result.hand_landmarks or []):
            handedness = result.handedness[index][0].category_name.lower() if result.handedness and result.handedness[index] else f"hand{index}"
            x = sum(landmark.x for landmark in landmarks) / len(landmarks) * width
            y = sum(landmark.y for landmark in landmarks) / len(landmarks) * height
            points.append((handedness, (float(x), float(y))))
        return points


def hand_detector(model_path: str | None) -> HandDetector | None:
    """A detector when MediaPipe and its model are available, otherwise None."""
    if not model_path or not Path(model_path).is_file():
        return None
    try:
        return MediaPipeHandDetector(Path(model_path))
    except Exception as exc:  # ImportError, or a model the installed MediaPipe cannot read
        logger.warning(f"[clinical-skills] Hand detection unavailable: {exc}")
        return None
