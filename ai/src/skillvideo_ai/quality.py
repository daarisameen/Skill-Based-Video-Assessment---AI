"""Quality gate: is this recording assessable at all?

Runs in seconds after upload. A failing recording is not assessed; the
student is asked to re-record straight away with the reasons in plain words.
Checks that cannot be measured on this server (hands in frame without the
MediaPipe extra) are reported with ``passed = None`` and do not fail the gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np

from skillvideo_ai.rubric import EvidenceType, Rubric

if TYPE_CHECKING:
    from skillvideo_ai.media import MediaInfo
    from skillvideo_ai.signals.markers import QrSighting

MIN_SHORT_SIDE_PX = 360
DARK_LUMA = 35.0
MIN_MEDIAN_LUMA = 45.0
MAX_MEDIAN_LUMA = 235.0
MAX_DARK_SHARE = 0.4
AUDIO_WINDOW_S = 0.5
MIN_SPEECH_DBFS = -40.0
AUDIO_PERCENTILE = 97  # learners speak in short bursts; a single click stays below this
MIN_HANDS_SHARE = 0.5
_SILENCE_DBFS = -120.0


@dataclass(frozen=True)
class QualityCheck:
    key: str
    passed: bool | None
    value: str
    threshold: str
    message: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialise for the job result."""
        return {"key": self.key, "passed": self.passed, "value": self.value, "threshold": self.threshold, "message": self.message}


@dataclass(frozen=True)
class QualityReport:
    checks: list[QualityCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True unless a measured check failed."""
        return all(check.passed is not False for check in self.checks)

    @property
    def message(self) -> str | None:
        """What the student should change, or None when the recording passed."""
        problems = [check.message for check in self.checks if check.passed is False and check.message]
        if not problems:
            return None
        return "Please record this attempt again. " + " ".join(problems)

    def to_dict(self) -> dict[str, object]:
        """Serialise for the job result."""
        return {"passed": self.passed, "message": self.message, "checks": [check.to_dict() for check in self.checks]}


def frame_luma(frame: np.ndarray) -> float:
    """Mean brightness (0-255) of a BGR frame."""
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())


def speech_level_dbfs(samples: np.ndarray, sample_rate: int) -> float:
    """Loudness of the louder speech: the 97th percentile of 0.5 s window levels, in dBFS.

    With several channels the loudest counts, so a clip-on microphone is judged on its own channel.
    """
    if samples.ndim > 1:
        return max((speech_level_dbfs(channel, sample_rate) for channel in samples), default=_SILENCE_DBFS)
    mono = samples
    window = max(1, int(sample_rate * AUDIO_WINDOW_S))
    count = mono.size // window
    if count == 0:
        return _SILENCE_DBFS
    windows = mono[: count * window].reshape(count, window)
    rms = np.sqrt(np.mean(windows.astype(np.float64) ** 2, axis=1))
    levels = 20.0 * np.log10(np.maximum(rms, 1e-6))
    return float(np.percentile(levels, AUDIO_PERCENTILE))


def needs_audio(rubric: Rubric) -> bool:
    """True when any criterion is scored on what the learner says."""
    return any(c.evidence in {EvidenceType.HEARD, EvidenceType.BOTH} for c in rubric.criteria)


def evaluate_quality(
    *,
    info: MediaInfo,
    rubric: Rubric,
    lumas: list[float],
    audio: tuple[np.ndarray, int] | None,
    hands_per_frame: list[int] | None,
    attempt_card: QrSighting | None,
    expected_card: str | None,
) -> QualityReport:
    """Run every check and collect the results."""
    capture = rubric.capture
    checks: list[QualityCheck] = []

    duration_ok = capture.min_duration_s <= info.duration_s <= capture.max_duration_s
    checks.append(
        QualityCheck(
            key="duration",
            passed=duration_ok,
            value=f"{info.duration_s:.0f} s",
            threshold=f"{capture.min_duration_s:.0f}-{capture.max_duration_s:.0f} s",
            message=None if duration_ok else f"The recording should last between {capture.min_duration_s:.0f} and {capture.max_duration_s:.0f} seconds.",
        )
    )

    long_side, short_side = max(info.width, info.height), min(info.width, info.height)
    resolution_ok = long_side >= capture.min_width_px and short_side >= MIN_SHORT_SIDE_PX
    checks.append(
        QualityCheck(
            key="resolution",
            passed=resolution_ok,
            value=f"{info.width}x{info.height}",
            threshold=f"at least {capture.min_width_px}x{MIN_SHORT_SIDE_PX}",
            message=None if resolution_ok else "Use the camera's normal video quality, not a low-resolution setting.",
        )
    )

    fps_ok = info.fps >= capture.min_fps
    checks.append(
        QualityCheck(
            key="frame_rate",
            passed=fps_ok,
            value=f"{info.fps:.0f} fps",
            threshold=f"at least {capture.min_fps:.0f} fps",
            message=None if fps_ok else "The video is too choppy; close other apps and record again.",
        )
    )

    if lumas:
        median = float(np.median(lumas))
        dark_share = sum(1 for value in lumas if value < DARK_LUMA) / len(lumas)
        light_ok = MIN_MEDIAN_LUMA <= median <= MAX_MEDIAN_LUMA and dark_share <= MAX_DARK_SHARE
        hint = "Turn on more light or move away from a bright window." if median > MAX_MEDIAN_LUMA else "Turn on more light so your hands are clearly visible."
        checks.append(
            QualityCheck(
                key="light",
                passed=light_ok,
                value=f"brightness {median:.0f}/255, {dark_share:.0%} dark",
                threshold=f"brightness {MIN_MEDIAN_LUMA:.0f}-{MAX_MEDIAN_LUMA:.0f}, at most {MAX_DARK_SHARE:.0%} dark",
                message=None if light_ok else hint,
            )
        )

    if needs_audio(rubric):
        if audio is None:
            checks.append(
                QualityCheck(
                    key="audio_level",
                    passed=False,
                    value="no audio track",
                    threshold=f"speech above {MIN_SPEECH_DBFS:.0f} dBFS",
                    message="The recording has no sound; allow microphone access and clip on the microphone.",
                )
            )
        else:
            level = speech_level_dbfs(*audio)
            audio_ok = level >= MIN_SPEECH_DBFS
            checks.append(
                QualityCheck(
                    key="audio_level",
                    passed=audio_ok,
                    value=f"{level:.0f} dBFS",
                    threshold=f"speech above {MIN_SPEECH_DBFS:.0f} dBFS",
                    message=None if audio_ok else "Your voice is too quiet; clip the microphone near your collar and speak up.",
                )
            )

    if not capture.check_hands:
        pass  # the skill does not need the hands in view throughout (for example, a conversation)
    elif hands_per_frame is None:
        checks.append(QualityCheck(key="hands_in_frame", passed=None, value="not measured", threshold=f"hands in at least {MIN_HANDS_SHARE:.0%} of frames"))
    elif hands_per_frame:
        share = sum(1 for count in hands_per_frame if count > 0) / len(hands_per_frame)
        hands_ok = share >= MIN_HANDS_SHARE
        checks.append(
            QualityCheck(
                key="hands_in_frame",
                passed=hands_ok,
                value=f"{share:.0%} of frames",
                threshold=f"at least {MIN_HANDS_SHARE:.0%}",
                message=None if hands_ok else "Keep both hands inside the camera frame for the whole attempt.",
            )
        )

    if expected_card:
        if attempt_card is None:
            checks.append(QualityCheck(key="attempt_card", passed=None, value="not shown", threshold="card shown at the start"))
        else:
            matches = attempt_card.text == expected_card
            checks.append(
                QualityCheck(
                    key="attempt_card",
                    passed=matches,
                    value="matches" if matches else "different attempt",
                    threshold="this attempt's card",
                    message=None if matches else "The attempt card in the video belongs to a different attempt; show your own card.",
                )
            )
    return QualityReport(checks=checks)
