"""Quality gate, speaker attribution, feedback order, data-residency rule and evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from skillvideo_ai.evaluation.metrics import (
    cohens_kappa,
    gwet_ac1,
    observed_agreement,
    run_consistency,
    share_within,
    wilson,
    word_error_rate,
)
from skillvideo_ai.feedback import build_feedback
from skillvideo_ai.fusion import CriterionFinding as Finding
from skillvideo_ai.fusion import Evidence, Utterance
from skillvideo_ai.media import MediaInfo
from skillvideo_ai.quality import evaluate_quality, speech_level_dbfs
from skillvideo_ai.rubric import Outcome, load_bundled_rubric
from skillvideo_ai.signals.markers import QrSighting
from skillvideo_ai.speech import ATTRIBUTION_CHANNEL, ATTRIBUTION_NONE, attribute_speakers, attribution_mode

BLS = load_bundled_rubric("bls-adult-mannequin.v1")


def _info(**overrides: object) -> MediaInfo:
    values = {"duration_s": 120.0, "width": 1280, "height": 720, "fps": 30.0, "video_codec": "h264", "has_audio": True, "audio_channels": 2, "audio_sample_rate": 16000}
    values.update(overrides)
    return MediaInfo(**values)  # type: ignore[arg-type]


def _speech(seconds: float = 4.0, amplitude: float = 0.2, rate: int = 16000) -> tuple[np.ndarray, int]:
    t = np.arange(int(seconds * rate)) / rate
    tone = amplitude * np.sin(2 * np.pi * 220 * t)
    return np.vstack([tone, tone * 0.1]).astype(np.float32), rate


# --- Quality gate -----------------------------------------------------------------------------


def test_good_recording_passes() -> None:
    report = evaluate_quality(info=_info(), rubric=BLS, lumas=[120.0] * 50, audio=_speech(), hands_per_frame=None, attempt_card=QrSighting(1.0, "A-1"), expected_card="A-1")
    assert report.passed
    assert report.message is None
    hands = next(c for c in report.checks if c.key == "hands_in_frame")
    assert hands.passed is None  # not measured never fails a recording


def test_dark_short_silent_recording_fails_with_reasons() -> None:
    report = evaluate_quality(
        info=_info(duration_s=12.0),
        rubric=BLS,
        lumas=[20.0] * 50,
        audio=_speech(amplitude=0.001),
        hands_per_frame=None,
        attempt_card=None,
        expected_card=None,
    )
    failed = {c.key for c in report.checks if c.passed is False}
    assert failed == {"duration", "light", "audio_level"}
    assert report.message is not None
    assert report.message.startswith("Please record this attempt again.")


def test_wrong_attempt_card_fails() -> None:
    report = evaluate_quality(info=_info(), rubric=BLS, lumas=[120.0] * 5, audio=_speech(), hands_per_frame=[2, 2, 1], attempt_card=QrSighting(1.0, "B-9"), expected_card="A-1")
    assert not report.passed
    assert any(c.key == "attempt_card" and c.passed is False for c in report.checks)


def test_missing_audio_track_fails_when_speech_is_scored() -> None:
    report = evaluate_quality(info=_info(has_audio=False, audio_channels=0), rubric=BLS, lumas=[120.0], audio=None, hands_per_frame=None, attempt_card=None, expected_card=None)
    assert any(c.key == "audio_level" and c.passed is False for c in report.checks)


def test_speech_level_uses_the_loudest_channel() -> None:
    audio, rate = _speech(amplitude=0.2)
    assert speech_level_dbfs(audio, rate) == pytest.approx(speech_level_dbfs(audio[0], rate))


# --- Speakers ---------------------------------------------------------------------------------


def test_channel_levels_decide_the_speaker() -> None:
    rate = 16000
    learner = np.zeros((2, rate * 6), dtype=np.float32)
    t = np.arange(rate) / rate
    learner[0, 0:rate] = 0.3 * np.sin(2 * np.pi * 200 * t)  # 0-1 s: learner's clip-on loud
    learner[1, 0:rate] = 0.03 * np.sin(2 * np.pi * 200 * t)
    learner[0, 2 * rate : 3 * rate] = 0.02 * np.sin(2 * np.pi * 200 * t)  # 2-3 s: room mic louder
    learner[1, 2 * rate : 3 * rate] = 0.2 * np.sin(2 * np.pi * 200 * t)
    learner[0, 4 * rate : 5 * rate] = 0.1 * np.sin(2 * np.pi * 200 * t)  # 4-5 s: equal
    learner[1, 4 * rate : 5 * rate] = 0.1 * np.sin(2 * np.pi * 200 * t)
    utterances = [Utterance(0.0, 1.0, "help"), Utterance(2.0, 3.0, "check breathing"), Utterance(4.0, 5.0, "clear")]
    labelled = attribute_speakers(utterances, learner, rate, learner_channel=0)
    assert [u.speaker for u in labelled] == ["learner", "other", "unknown"]


def test_attribution_needs_two_channels_and_a_channel_index() -> None:
    assert attribution_mode(_info(audio_channels=2), 0) == ATTRIBUTION_CHANNEL
    assert attribution_mode(_info(audio_channels=1), 0) == ATTRIBUTION_NONE
    assert attribution_mode(_info(audio_channels=2), None) == ATTRIBUTION_NONE
    assert attribution_mode(_info(audio_channels=2), 3) == ATTRIBUTION_NONE


# --- Feedback ---------------------------------------------------------------------------------


def _finding(key: str, outcome: Outcome, start: float | None = None) -> Finding:
    evidence = (Evidence(start, start + 1, "seen"),) if start is not None else ()
    return Finding(key, outcome, uncertain=False, flags=(), evidence=evidence, runs=(), reason="")


def test_feedback_is_faculty_lines_in_a_fixed_order() -> None:
    findings = [
        _finding("scene_checked", Outcome.PERFORMED, 1.0),
        _finding("arm_position", Outcome.NOT_PERFORMED, 30.0),
        _finding("help_called", Outcome.NOT_PERFORMED),
        _finding("rescue_breaths_given", Outcome.NOT_ASSESSABLE),
    ]
    items = build_feedback(BLS, findings)
    assert [i.criterion_key for i in items] == ["help_called", "arm_position", "rescue_breaths_given", "scene_checked"]
    assert items[0].critical
    assert items[0].line == BLS.criterion("help_called").feedback.not_performed
    assert items[1].at_s == 30.0
    assert items[3].to_dict()["outcome"] == "performed"


# --- Metrics ----------------------------------------------------------------------------------


def test_agreement_metrics() -> None:
    faculty = ["p", "p", "n", "n", "p", "na", "p", "n"]
    ai = ["p", "p", "n", "p", "p", "na", "p", "n"]
    assert observed_agreement(faculty, ai) == pytest.approx(7 / 8)
    kappa = cohens_kappa(faculty, ai)
    assert kappa is not None
    assert 0.7 < kappa < 0.9
    ac1 = gwet_ac1(faculty, ai)
    assert ac1 is not None
    assert ac1 > kappa  # AC1 is not dragged down by skewed prevalence
    assert cohens_kappa(["p"] * 5, ["p"] * 5) is None or cohens_kappa(["p"] * 5, ["p"] * 5) == 1.0


def test_proportion_has_a_confidence_interval() -> None:
    p = wilson(45, 50)
    assert p.value == pytest.approx(0.9)
    assert p.low < 0.9 < p.high
    assert wilson(0, 0).value is None


def test_step_localisation_and_consistency() -> None:
    assert share_within([0.5, 1.9, 2.5, -1.0], 2.0).value == pytest.approx(0.75)
    consistency = run_consistency([["p", "p", "p"], ["p", "n", "p"], ["n", "n", "n"]])
    assert consistency.value == pytest.approx(2 / 3)


def test_word_error_rate() -> None:
    assert word_error_rate("call for help now", "call for help now") == 0.0
    assert word_error_rate("call for help now", "call help now") == pytest.approx(0.25)
    assert word_error_rate("", "") is None
