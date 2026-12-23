"""Mannequin sensor (QCPR) data: parsing, clock alignment and summary.

QCPR exports differ by mannequin and app version, and the lab's export
format is still an open question in the design. This module therefore reads
one normalised CSV layout, one row per compression, and accepts common
header spellings:

- time: ``time_s`` / ``time`` / ``timestamp`` / ``t`` in seconds, ``time_ms``
  in milliseconds, or ``mm:ss(.s)`` text
- depth: ``depth_mm`` / ``depth`` in millimetres, or ``depth_cm`` in centimetres
- recoil: ``recoil_complete`` / ``full_recoil`` / ``recoil`` as 1/0, yes/no or true/false

A converter for the lab's real export is a small mapping onto these columns.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

import numpy as np

from skillvideo_ai.signals.compression import CompressionAnalysis, analyse_compression_times

_TIME_SECONDS = ("time_s", "time", "timestamp", "t", "seconds")
_TIME_MS = ("time_ms", "timestamp_ms", "ms")
_DEPTH_MM = ("depth_mm", "depth", "depth (mm)")
_DEPTH_CM = ("depth_cm", "depth (cm)")
_RECOIL = ("recoil_complete", "full_recoil", "recoil", "release_complete")
_TRUE = {"1", "yes", "y", "true", "t", "full", "complete"}
_FALSE = {"0", "no", "n", "false", "f", "incomplete", "partial"}
_MM_PER_CM = 10.0
_MS_PER_S = 1000.0
_SECONDS_PER_MINUTE = 60.0
DEFAULT_ALIGN_SEARCH_S = 60.0
DEFAULT_ALIGN_TOLERANCE_S = 0.15
_ALIGN_STEP_S = 0.05
_MIN_ALIGN_MATCH_SHARE = 0.5


class QcprFormatError(ValueError):
    """Raised when a QCPR file cannot be read."""


@dataclass(frozen=True)
class QcprRecord:
    """One compression as recorded by the mannequin."""

    time_s: float
    depth_mm: float | None
    recoil_complete: bool | None


@dataclass(frozen=True)
class QcprSummary:
    """QCPR measures on the video clock."""

    offset_s: float
    compressions: CompressionAnalysis
    median_depth_mm: float | None
    depth_values_mm: tuple[float, ...]
    full_recoil_share: float | None

    def depth_share_in_range(self, low_mm: float, high_mm: float) -> float | None:
        """Share of compressions with depth in ``[low_mm, high_mm]``."""
        if not self.depth_values_mm:
            return None
        inside = sum(1 for depth in self.depth_values_mm if low_mm <= depth <= high_mm)
        return inside / len(self.depth_values_mm)

    def to_dict(self) -> dict[str, object]:
        """Serialise for the job result."""
        median = self.median_depth_mm
        return {
            "offsetS": round(self.offset_s, 2),
            "compressionCount": self.compressions.compression_count,
            "medianDepthMm": None if median is None else round(median, 1),
            "fullRecoilShare": None if self.full_recoil_share is None else round(self.full_recoil_share, 3),
            "compressions": self.compressions.to_dict(),
        }


def _find(headers: dict[str, str], names: tuple[str, ...]) -> str | None:
    for name in names:
        if name in headers:
            return headers[name]
    return None


def _parse_time(text: str, *, milliseconds: bool) -> float:
    value = text.strip()
    if ":" in value:
        minutes, seconds = value.rsplit(":", 1)
        return float(minutes) * _SECONDS_PER_MINUTE + float(seconds)
    number = float(value)
    return number / _MS_PER_S if milliseconds else number


def _parse_bool(text: str) -> bool | None:
    value = text.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return None


def parse_qcpr_csv(text: str) -> list[QcprRecord]:
    """Parse a normalised QCPR CSV, one row per compression.

    Raises:
        QcprFormatError: When no time column exists or a row cannot be read.
    """
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    if not reader.fieldnames:
        msg = "QCPR file has no header row."
        raise QcprFormatError(msg)
    headers = {name.strip().lower(): name for name in reader.fieldnames}
    time_ms_column = _find(headers, _TIME_MS)
    time_column = time_ms_column or _find(headers, _TIME_SECONDS)
    if time_column is None:
        msg = f"QCPR file needs a time column; found {sorted(headers)}."
        raise QcprFormatError(msg)
    depth_mm_column = _find(headers, _DEPTH_MM)
    depth_cm_column = None if depth_mm_column else _find(headers, _DEPTH_CM)
    recoil_column = _find(headers, _RECOIL)

    records: list[QcprRecord] = []
    for line_number, row in enumerate(reader, start=2):
        raw_time = (row.get(time_column) or "").strip()
        if not raw_time:
            continue
        try:
            time_s = _parse_time(raw_time, milliseconds=time_ms_column is not None)
            depth: float | None = None
            if depth_mm_column and (row.get(depth_mm_column) or "").strip():
                depth = float(row[depth_mm_column])
            elif depth_cm_column and (row.get(depth_cm_column) or "").strip():
                depth = float(row[depth_cm_column]) * _MM_PER_CM
        except ValueError as exc:
            msg = f"QCPR file line {line_number}: {exc}"
            raise QcprFormatError(msg) from exc
        recoil = _parse_bool(row.get(recoil_column) or "") if recoil_column else None
        records.append(QcprRecord(time_s=time_s, depth_mm=depth, recoil_complete=recoil))
    records.sort(key=lambda record: record.time_s)
    return records


def estimate_offset(
    video_times_s: tuple[float, ...] | list[float],
    qcpr_times_s: list[float],
    *,
    search_s: float = DEFAULT_ALIGN_SEARCH_S,
    tolerance_s: float = DEFAULT_ALIGN_TOLERANCE_S,
) -> float | None:
    """Find the shift that maps QCPR time onto video time.

    Tries every shift in ``[-search_s, search_s]`` and keeps the one that
    matches the most QCPR compressions to a video compression within
    ``tolerance_s``. Returns None when fewer than half can be matched, which
    means the two recordings probably do not belong together.
    """
    if not video_times_s or not qcpr_times_s:
        return None
    video = np.sort(np.asarray(video_times_s, dtype=float))
    qcpr = np.asarray(qcpr_times_s, dtype=float)
    best_shift, best_matches = 0.0, -1
    for shift in np.arange(-search_s, search_s + _ALIGN_STEP_S / 2, _ALIGN_STEP_S):
        matches = int(np.count_nonzero(np.abs(_residuals(video, qcpr + shift)) <= tolerance_s))
        if matches > best_matches:
            best_shift, best_matches = float(shift), matches
    if best_matches < _MIN_ALIGN_MATCH_SHARE * min(video.size, qcpr.size):
        return None
    # The grid finds the first shift of a plateau; centre it on the matched pairs.
    residuals = _residuals(video, qcpr + best_shift)
    matched = residuals[np.abs(residuals) <= tolerance_s]
    return round(best_shift + float(np.median(matched)), 3)


def _residuals(video: np.ndarray, shifted: np.ndarray) -> np.ndarray:
    """Signed distance from each shifted QCPR time to the nearest video compression."""
    upper = np.clip(np.searchsorted(video, shifted), 0, video.size - 1)
    lower = np.clip(upper - 1, 0, video.size - 1)
    to_lower, to_upper = video[lower] - shifted, video[upper] - shifted
    return np.where(np.abs(to_lower) <= np.abs(to_upper), to_lower, to_upper)


def summarise_qcpr(records: list[QcprRecord], *, offset_s: float = 0.0) -> QcprSummary:
    """Summarise QCPR records on the video clock (QCPR time + ``offset_s``)."""
    times = [record.time_s + offset_s for record in records]
    depths = tuple(record.depth_mm for record in records if record.depth_mm is not None)
    recoils = [record.recoil_complete for record in records if record.recoil_complete is not None]
    return QcprSummary(
        offset_s=offset_s,
        compressions=analyse_compression_times(times, source="qcpr"),
        median_depth_mm=float(np.median(depths)) if depths else None,
        depth_values_mm=depths,
        full_recoil_share=(sum(1 for value in recoils if value) / len(recoils)) if recoils else None,
    )
