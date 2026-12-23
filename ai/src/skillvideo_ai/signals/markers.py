"""Printed markers in the capture scene: the QR attempt card and the capture mat.

The QR attempt card is shown at the start of a recording. Finding it links
the recording to its attempt and marks time zero.

The capture mat carries four ArUco corner markers at known positions. Their
homography maps image pixels to mat centimetres, so code can say which zone
of the mat a hand is in ("the gloved hand left the sterile field").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    from skillvideo_ai.rubric import MatSpec

DEFAULT_QR_SEARCH_S = 20.0
DEFAULT_MIN_OUTSIDE_S = 0.5
ARUCO_DICTIONARY = cv2.aruco.DICT_4X4_50
_CORNER_COUNT = 4
_MIN_POLYGON_POINTS = 3
_COLOUR_DIMENSIONS = 3


@dataclass(frozen=True)
class QrSighting:
    """The first time the attempt card's QR code was read."""

    time_s: float
    text: str


def find_attempt_card(frames: Iterable[tuple[float, np.ndarray]], *, search_s: float = DEFAULT_QR_SEARCH_S) -> QrSighting | None:
    """Return the first QR code readable in the opening ``search_s`` seconds."""
    detector = cv2.QRCodeDetector()
    for time_s, frame in frames:
        if time_s > search_s:
            break
        text, points, _ = detector.detectAndDecode(frame)
        if points is not None and text:
            return QrSighting(time_s=float(time_s), text=text.strip())
    return None


@dataclass(frozen=True)
class MatLayout:
    """Physical layout of a capture mat.

    ``marker_centres_cm`` maps each corner marker id to the position of its
    centre on the mat, in centimetres from the mat's top-left corner.
    ``zones`` maps a zone name to a polygon in the same coordinates.
    """

    marker_centres_cm: dict[int, tuple[float, float]]
    zones: dict[str, tuple[tuple[float, float], ...]]

    @classmethod
    def from_spec(cls, spec: MatSpec) -> MatLayout:
        """Build a layout from the rubric's capture mat; marker keys are ArUco ids."""
        return cls(
            marker_centres_cm={int(key): (float(value[0]), float(value[1])) for key, value in spec.marker_centres_cm.items()},
            zones={str(name): tuple((float(x), float(y)) for x, y in polygon) for name, polygon in spec.zones.items()},
        )


class MatMapper:
    """Maps image points to mat coordinates for one camera position."""

    def __init__(self, layout: MatLayout, homography: np.ndarray) -> None:
        self.layout = layout
        self.homography = homography

    @classmethod
    def detect(cls, frame: np.ndarray, layout: MatLayout) -> MatMapper | None:
        """Locate the mat in ``frame``; None unless all corner markers are visible."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == _COLOUR_DIMENSIONS else frame
        detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARY), cv2.aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None:
            return None
        image_points: list[tuple[float, float]] = []
        mat_points: list[tuple[float, float]] = []
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            centre_cm = layout.marker_centres_cm.get(int(marker_id))
            if centre_cm is None:
                continue
            centre_px = marker_corners.reshape(-1, 2).mean(axis=0)
            image_points.append((float(centre_px[0]), float(centre_px[1])))
            mat_points.append(centre_cm)
        if len(image_points) < _CORNER_COUNT:
            return None
        homography, _ = cv2.findHomography(np.asarray(image_points, dtype=np.float32), np.asarray(mat_points, dtype=np.float32))
        if homography is None:
            return None
        return cls(layout, homography)

    def to_mat(self, points_px: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Convert image pixels to mat centimetres."""
        if not points_px:
            return []
        source = np.asarray(points_px, dtype=np.float32).reshape(-1, 1, 2)
        mapped = cv2.perspectiveTransform(source, self.homography).reshape(-1, 2)
        return [(float(x), float(y)) for x, y in mapped]

    def zone_of(self, point_cm: tuple[float, float]) -> str | None:
        """Name of the first zone containing ``point_cm``, or None."""
        for name, polygon in self.layout.zones.items():
            if len(polygon) < _MIN_POLYGON_POINTS:
                continue
            contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
            if cv2.pointPolygonTest(contour, point_cm, measureDist=False) >= 0:
                return name
        return None


@dataclass(frozen=True)
class ZoneEvent:
    """A tracked point entering or leaving a zone."""

    time_s: float
    point: str
    zone: str | None
    previous_zone: str | None


def zone_events(samples: Iterable[tuple[float, str, tuple[float, float]]], mapper: MatMapper) -> list[ZoneEvent]:
    """Turn ``(time_s, point_name, image_point)`` samples into zone changes."""
    current: dict[str, str | None] = {}
    events: list[ZoneEvent] = []
    for time_s, point_name, point_px in samples:
        mat_point = mapper.to_mat([point_px])[0]
        zone = mapper.zone_of(mat_point)
        if point_name not in current or current[point_name] != zone:
            if point_name in current:
                events.append(ZoneEvent(time_s=time_s, point=point_name, zone=zone, previous_zone=current[point_name]))
            current[point_name] = zone
    return events


def count_zone_exits(events: list[ZoneEvent], zone: str, *, min_outside_s: float = DEFAULT_MIN_OUTSIDE_S) -> int:
    """Count times a tracked point left ``zone`` and stayed out for at least ``min_outside_s``.

    A point that leaves and never comes back counts once. Shorter excursions
    are tracking jitter at the zone's edge and are ignored.
    """
    exits = 0
    left_at: dict[str, float] = {}
    for event in sorted(events, key=lambda item: item.time_s):
        if event.previous_zone == zone and event.zone != zone:
            left_at[event.point] = event.time_s
        elif event.zone == zone and event.point in left_at and event.time_s - left_at.pop(event.point) >= min_outside_s:
            exits += 1
    return exits + len(left_at)
