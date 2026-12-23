"""PSKUS ground truth and the pass-A evaluation harness."""

# ruff: noqa: ARG002, ARG005 - fakes keep the signatures of the interfaces they replace

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest

from skillvideo_ai.adapters import UsageRecord
from skillvideo_ai.evaluation import harness
from skillvideo_ai.evaluation.pskus import UNKNOWN, ground_truth_steps, load_dataset, mask_reactions, merge_codes
from skillvideo_ai.fusion import StepFinding
from skillvideo_ai.media import MediaInfo
from skillvideo_ai.rubric import load_bundled_rubric

if TYPE_CHECKING:
    from pathlib import Path

HAND_HYGIENE = load_bundled_rubric("hand-hygiene-who.v1")


def test_hand_hygiene_rubric_matches_the_dataset_codes() -> None:
    assert [step.key for step in HAND_HYGIENE.steps] == ["palm_to_palm", "palm_over_dorsum", "fingers_interlaced", "backs_of_fingers", "thumbs", "fingertips"]
    assert HAND_HYGIENE.capture.face_blur is False


def test_codes_need_a_strict_majority() -> None:
    assert merge_codes([[1, 1, 2, 7], [1, 3, 2, 0]]) == [1, UNKNOWN, 2, 0]
    assert merge_codes([[1, 2], [1, 3], [1, 2]]) == [1, 2]


def test_reaction_frames_are_masked() -> None:
    masked = mask_reactions([1] * 40 + [2] * 40, frames=5)
    assert masked[34] == 1
    assert masked[35:45] == [UNKNOWN] * 10
    assert masked[45] == 2


def test_first_long_enough_run_is_the_step() -> None:
    codes = [0] * 30 + [1] * 15 + [0] * 30 + [1] * 60 + [0] * 30
    steps = ground_truth_steps(codes, fps=30.0)
    assert steps["palm_to_palm"].present
    assert steps["palm_to_palm"].start_s == pytest.approx(75 / 30)
    assert steps["palm_to_palm"].end_s == pytest.approx(135 / 30)
    assert not steps["thumbs"].present


def _write_dataset(root: Path) -> None:
    labels = [{"is_washing": True, "code": 1}] * 60 + [{"is_washing": True, "code": 3}] * 60 + [{"is_washing": False, "code": 0}] * 30
    (root / "DataSet1" / "videos").mkdir(parents=True)
    (root / "DataSet1" / "videos" / "wash1.mp4").write_bytes(b"video")
    (root / "DataSet1" / "videos" / "wash2.mp4").write_bytes(b"video")
    for annotator in (1, 2):
        folder = root / "DataSet1" / "Annotations" / f"Annotator{annotator}"
        folder.mkdir(parents=True)
        (folder / "wash1.json").write_text(json.dumps({"labels": labels}))
    only_one = root / "DataSet1" / "Annotations" / "Annotator3"
    only_one.mkdir(parents=True)
    (only_one / "wash2.json").write_text(json.dumps({"labels": labels}))


def test_dataset_loader_skips_single_annotator_videos(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    videos = load_dataset(tmp_path)
    assert [video.name for video in videos] == ["wash1"]
    assert videos[0].annotators == 2
    assert videos[0].steps["palm_to_palm"].start_s == 0.0
    assert videos[0].steps["fingers_interlaced"].present
    assert not videos[0].steps["fingertips"].present


class FakeVision:
    name = "fake:vision"

    async def find_steps(self, video: Path, duration_s: float, rubric: Any, fps: float) -> tuple[list[StepFinding], UsageRecord]:
        return [
            StepFinding("palm_to_palm", "found", 0.5, 2.5),
            StepFinding("fingers_interlaced", "absent"),
            StepFinding("fingertips", "absent"),
        ], UsageRecord("step_finding", "fake", "vision", 10, 2, 1.0)


def test_harness_scores_presence_and_timing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_dataset(tmp_path)
    monkeypatch.setattr(harness, "probe", lambda path: MediaInfo(5.0, 640, 480, 30.0, "h264", has_audio=False, audio_channels=0, audio_sample_rate=0))
    monkeypatch.setattr(harness, "make_silent_proxy", lambda source, target, **kwargs: target.write_bytes(b"proxy"))
    report = asyncio.run(harness.evaluate(load_dataset(tmp_path), FakeVision(), HAND_HYGIENE, 2.0))  # type: ignore[arg-type]
    summary = report["summary"]
    assert report["failures"] == []
    assert summary["steps"] == 6
    assert summary["presenceAgreement"] == pytest.approx(5 / 6)  # fingers_interlaced was missed
    assert summary["localisedWithin2s"]["value"] == 1.0
    palm = next(row for row in report["rows"] if row["stepKey"] == "palm_to_palm")
    assert palm["localisationErrorS"] == pytest.approx(0.5)
