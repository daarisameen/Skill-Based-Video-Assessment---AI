"""The attempt and clip jobs end to end, with fake storage and models.

ffmpeg is replaced by file copies (and a WAV writer for audio) so the test
runs anywhere; frames are still decoded by OpenCV from a synthetic video in
which a textured block moves like chest compressions at 110 per minute.
"""

# ruff: noqa: ARG001, ARG002, ARG005 - fakes keep the signatures of the interfaces they replace

from __future__ import annotations

import asyncio
import dataclasses
import json
import shutil
import wave
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest

from skillvideo_ai import pipeline
from skillvideo_ai.adapters import ModelCallError, UsageRecord
from skillvideo_ai.checklist import ChecklistDraft, build_rubric
from skillvideo_ai.config import ClinicalSkillsConfig
from skillvideo_ai.fusion import Observation, StepFinding, Utterance
from skillvideo_ai.media import MediaInfo
from skillvideo_ai.models import AttemptJobRequest, ClipJobRequest
from skillvideo_ai.privacy import Placement
from skillvideo_ai.rubric import load_bundled_rubric

if TYPE_CHECKING:
    from pathlib import Path

BLS = load_bundled_rubric("bls-adult-mannequin.v1")
CONTAINER = "clinical-skills"
PREFIX = "org-1/attempts/a-1/"
UPLOAD = f"{PREFIX}upload/original.webm"
FPS = 15.0
SECONDS = 40.0
AUDIO_RATE = 8000
STEP_TIMES = {
    "scene_safety": (0.0, 3.0),
    "responsiveness": (3.0, 7.0),
    "call_for_help": (7.0, 9.0),
    "breathing_check": (9.0, 15.0),
    "compressions": (15.0, 33.0),
    "rescue_breaths": (33.0, 36.0),
    "aed": (36.0, 40.0),
}


def _write_video(path: Path, *, brightness: int = 130) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 360))
    rng = np.random.default_rng(1)
    texture = rng.integers(0, 255, (90, 120, 3), dtype=np.uint8)
    for index in range(int(SECONDS * FPS)):
        t = index / FPS
        frame = np.full((360, 640, 3), brightness, dtype=np.uint8)
        compressing = 15.0 <= t < 24.0 or 27.0 <= t < 33.0  # a pause for breaths in between
        top = int(130 + (15 * np.sin(2 * np.pi * 110 / 60 * t) if compressing else 0))
        frame[top : top + 90, 260:380] = texture
        writer.write(frame)
    writer.release()


def _write_wav(path: Path) -> None:
    t = np.arange(int(SECONDS * AUDIO_RATE)) / AUDIO_RATE
    learner = 0.05 * np.sin(2 * np.pi * 180 * t)
    room = 0.005 * np.sin(2 * np.pi * 180 * t)
    loud = (t >= 7.5) & (t < 8.5)
    learner[loud] = 0.3 * np.sin(2 * np.pi * 180 * t[loud])
    stereo = (np.stack([learner, room], axis=1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(AUDIO_RATE)
        handle.writeframes(stereo.tobytes())


class FakeStore:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.deleted: list[str] = []

    async def download(self, container: str, path: str, target: Path) -> None:
        assert container == CONTAINER
        target.write_bytes(self.blobs[path])

    async def read_text(self, container: str, path: str) -> str:
        return self.blobs[path].decode("utf-8")

    async def upload_file(self, container: str, path: str, source: Path, content_type: str) -> None:
        assert content_type == "video/mp4"
        self.blobs[path] = source.read_bytes()

    async def upload_json(self, container: str, path: str, data: dict[str, Any]) -> None:
        self.blobs[path] = json.dumps(data).encode("utf-8")

    async def delete(self, container: str, path: str) -> None:
        self.deleted.append(path)
        self.blobs.pop(path, None)

    def json(self, path: str) -> dict[str, Any]:
        return json.loads(self.blobs[path])


class FakeVision:
    name = "vertex:fake-vision"

    def __init__(
        self,
        placement: Placement | None = None,
        *,
        fail: bool | ModelCallError = False,
        absent: tuple[str, ...] = (),
        failing_inspections: dict[tuple[str, int], ModelCallError] | None = None,
    ) -> None:
        self.placement = placement or Placement("vertex", "us-central1", self_hosted=False)
        self.fail = fail
        self.absent = absent  # steps pass A reports as absent
        self.failing_inspections = failing_inspections or {}  # (step, run) -> the error that inspection raises
        self.inspections: list[tuple[str, int, float]] = []
        self.rechecks: list[tuple[str, str, float]] = []  # whole-recording inspections: step, clip file, fps

    async def find_steps(self, video: Path, duration_s: float, rubric: Any, fps: float) -> tuple[list[StepFinding], UsageRecord]:
        if self.fail:
            raise self.fail if isinstance(self.fail, ModelCallError) else ModelCallError("quota exhausted")
        assert 0 < fps <= 24
        found = [StepFinding(key, "absent" if key in self.absent else "found", *((None, None) if key in self.absent else times)) for key, times in STEP_TIMES.items()]
        return found, UsageRecord("step_finding", "vertex", "fake", 100, 20, 5.0)

    async def inspect_step(
        self, clip: Path, clip_duration_s: float, rubric: Any, step: Any, criteria: list[Any], run: int, fps: float, *, whole_recording: bool = False
    ) -> tuple[dict[str, Observation], UsageRecord]:
        self.inspections.append((step.key, run, fps))
        if whole_recording:
            self.rechecks.append((step.key, clip.name, fps))
        if (step.key, run) in self.failing_inspections:
            raise self.failing_inspections[step.key, run]
        # Times are relative to the clip, which starts 2 s before the step (or at 0 for the whole recording).
        observations = {c.key: Observation(c.key, "performed", 2.5, 3.5, "visible") for c in criteria}
        if step.key == "compressions" and run == 1:
            observations["arm_position"] = Observation("arm_position", "not_performed", 3.0, 4.0, "bent elbows")
        return observations, UsageRecord("step_recheck" if whole_recording else "step_inspection", "vertex", "fake", 50, 10, 3.0)


class FakeSpeech:
    name = "vertex:fake-speech"
    placement = Placement("vertex", "us-central1", self_hosted=False)

    async def transcribe(self, audio: Path, duration_s: float, rubric: Any) -> tuple[list[Utterance], UsageRecord]:
        return [Utterance(7.6, 8.4, "Help! Call 108")], UsageRecord("transcription", "vertex", "fake", 30, 5, 2.0)


@pytest.fixture
def media(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Replace the ffmpeg steps with copies; probing reads the file with OpenCV."""
    state: dict[str, Any] = {"brightness": 130}

    def probe(path: Path, *, count_frames: bool = False) -> MediaInfo:
        capture = cv2.VideoCapture(str(path))
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        return MediaInfo(
            frames / fps,
            width,
            height,
            fps,
            "mpeg4",
            has_audio=True,
            audio_channels=2,
            audio_sample_rate=AUDIO_RATE,
            frame_count=int(frames) if count_frames else 0,
        )

    def copy(source: Path, target: Path, *args: Any, **kwargs: Any) -> None:
        shutil.copyfile(source, target)

    monkeypatch.setattr(pipeline, "probe", probe)
    monkeypatch.setattr(pipeline, "normalise", copy)
    monkeypatch.setattr(pipeline, "make_silent_proxy", copy)
    monkeypatch.setattr(pipeline, "cut_clip", copy)
    monkeypatch.setattr(pipeline, "extract_audio", lambda source, target, **kwargs: _write_wav(target))
    monkeypatch.setattr(pipeline, "extract_speech_audio", lambda source, target, **kwargs: target.write_bytes(b"flac"))
    return state


def _deps(store: FakeStore, tmp_path: Path, vision: Any = None, speech: Any = None, **config: Any) -> pipeline.PipelineDeps:
    return pipeline.PipelineDeps(
        config=ClinicalSkillsConfig(inspection_runs=3, **config),
        store=store,  # type: ignore[arg-type]
        vision=vision,
        vision_unavailable=None if vision else "Vision passes are switched off.",
        speech=speech,
        speech_unavailable=None if speech else "Transcription is switched off.",
        work_dir=tmp_path,
    )


def _store_with_video(tmp_path: Path, brightness: int = 130) -> FakeStore:
    video = tmp_path / "upload.mp4"
    _write_video(video, brightness=brightness)
    store = FakeStore()
    store.blobs[UPLOAD] = video.read_bytes()
    return store


def _request(**overrides: Any) -> AttemptJobRequest:
    data: dict[str, Any] = {
        "attemptId": "a-1",
        "organizationId": "org-1",
        "lane": "review",
        "subject": "real_student",
        "analysis": "full",
        "storage": {"container": CONTAINER, "recordingPath": UPLOAD, "outputPrefix": PREFIX},
        "rubric": BLS.model_dump(mode="json", by_alias=True),
        "learnerAudioChannel": 0,
    }
    data.update(overrides)
    return AttemptJobRequest.model_validate(data)


async def _no_progress(stage: str) -> None:
    return None


def test_full_analysis_writes_a_complete_result(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    vision = FakeVision()
    outcome = asyncio.run(pipeline.run_attempt(_request(), _deps(store, tmp_path, vision, FakeSpeech()), _no_progress))

    assert outcome == {"attempt_id": "a-1", "outcome": "analysed", "result_path": f"{PREFIX}result.json", "recording_path": f"{PREFIX}recording.mp4"}
    assert f"{PREFIX}recording.mp4" in store.blobs
    assert store.deleted == [UPLOAD]
    result = store.json(f"{PREFIX}result.json")
    assert result["outcome"] == "analysed"
    assert result["rubric"]["contentHash"] == BLS.content_hash()
    assert result["recording"]["originalDeleted"] is True
    assert result["quality"]["passed"] is True
    assert result["models"]["vision"] == "vertex:fake-vision"
    assert result["prompts"]["stepFinding"] == "step-finding/v4"

    findings = {f["criterionKey"]: f for f in result["findings"]}
    assert set(findings) == {c.key for c in BLS.criteria}
    assert findings["help_called"]["outcome"] == "performed"
    assert findings["help_called"]["flags"] == []  # the learner's own channel, not unattributed
    assert findings["breathing_checked"]["outcome"] == "performed"
    assert findings["breathing_checked"]["evidence"][0]["startS"] == pytest.approx(7.0 + 2.5)  # clip starts 2 s before the step
    assert findings["arm_position"]["outcome"] == "performed"
    assert "runs_disagree" in findings["arm_position"]["flags"]
    assert findings["compression_rate"]["outcome"] == "performed"
    assert findings["compression_depth"]["outcome"] == "not_assessable"  # no QCPR file
    assert result["signals"]["compressions"]["medianRateCpm"] == pytest.approx(110, abs=4)
    assert result["transcript"]["attribution"] == "channel"
    assert result["transcript"]["utterances"][0]["speaker"] == "learner"
    assert [item["outcome"] for item in result["feedback"]][-1] == "performed"
    inspected = {"scene_safety", "responsiveness", "breathing_check", "compressions", "rescue_breaths", "aed"}  # call_for_help is only heard
    assert {key for key, _, _ in vision.inspections} == inspected
    assert len(result["usage"]) == 1 + 1 + 3 * len(inspected)  # transcription, step finding, three runs per inspected step
    assert all(0 < fps <= 24 for _, _, fps in vision.inspections)


class FakeLanguage:
    name = "vertex:fake-language"

    def __init__(self, placement: Placement | None = None, *, fail: bool | ModelCallError = False, speakers: dict[int, str] | None = None) -> None:
        self.placement = placement or Placement("vertex", "us-central1", self_hosted=False)
        self.fail = fail
        self.speakers = speakers or {}  # who said each line, judged from what was said
        self.prompts: list[str] = []

    async def complete_json(self, stage: str, system: str, prompt: str, schema: Any, attachment: Any = None) -> tuple[Any, UsageRecord]:
        self.prompts.append(prompt)
        if self.fail:
            raise self.fail if isinstance(self.fail, ModelCallError) else ModelCallError("quota exhausted")
        # "Help! Call 108" (line 0) asks for help in other words than the checklist's example phrase.
        answer = {
            "matches": [{"criterionKey": "calls_for_help", "utteranceIndexes": [0]}],
            "speakers": [{"index": index, "speaker": speaker} for index, speaker in self.speakers.items()],
        }
        return schema.model_validate(answer), UsageRecord(stage, "vertex", "fake", 20, 4, 1.0)


def _checklist_rubric() -> dict[str, Any]:
    draft = ChecklistDraft.model_validate(
        {
            "title": "Calling for help",
            "steps": [
                {
                    "title": "Getting help",
                    "onCamera": "The student shouts for help beside the mannequin.",
                    "items": [
                        {"text": "Calls for help", "shownBy": "saying", "say": "Asks someone to get help.", "phrases": ["can someone get help"]},
                        {"text": "Kneels beside the patient", "shownBy": "doing", "question": "Does the student kneel?", "performedWhen": "The student kneels beside the patient."},
                    ],
                }
            ],
        }
    )
    rubric, _ = build_rubric(draft, "checklist-abc")
    return rubric.model_dump(mode="json", by_alias=True)


def test_checklist_speech_is_matched_by_meaning(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    deps = _deps(store, tmp_path, None, FakeSpeech())
    deps.language = language = FakeLanguage()
    asyncio.run(pipeline.run_attempt(_request(lane="practice", rubric=_checklist_rubric()), deps, _no_progress))

    result = store.json(f"{PREFIX}result.json")
    assert result["outcome"] == "analysed"
    assert "hands_in_frame" not in {check["key"] for check in result["quality"]["checks"]}
    findings = {f["criterionKey"]: f for f in result["findings"]}
    assert findings["calls_for_help"]["outcome"] == "performed"
    assert findings["calls_for_help"]["evidence"][0]["note"] == "Help! Call 108"
    assert findings["kneels_beside_the_patient"]["outcome"] == "not_assessable"  # vision is off in this test
    assert result["models"]["language"] == "vertex:fake-language"
    assert result["models"]["speechMatchingUnavailable"] is None
    assert result["prompts"]["speechMatching"] == "speech-matching/v3"
    assert [record["stage"] for record in result["usage"]] == ["transcription", "speech_matching"]
    assert "[0] 7.6-8.4 s, learner: Help! Call 108" in language.prompts[0]
    assert result["transcript"]["attribution"] == "channel"  # the learner's channel decides; the model is not asked to
    help_call = findings["calls_for_help"]
    assert (help_call["shownBy"], help_call["done"], help_call["explained"]) == ("saying", None, True)
    kneel = findings["kneels_beside_the_patient"]
    assert (kneel["shownBy"], kneel["done"], kneel["explained"]) == ("doing", None, False)


@pytest.mark.parametrize(("speakers", "credited"), [({0: "learner"}, "yes"), ({0: "other"}, "no"), ({}, "unsure")], ids=["learner", "someone else", "not said"])
def test_without_a_learner_channel_who_spoke_comes_from_what_was_said(media: dict[str, Any], tmp_path: Path, speakers: dict[int, str], credited: str) -> None:
    store = _store_with_video(tmp_path)
    deps = _deps(store, tmp_path, None, FakeSpeech())
    deps.language = language = FakeLanguage(speakers=speakers)
    asyncio.run(pipeline.run_attempt(_request(lane="practice", rubric=_checklist_rubric(), learnerAudioChannel=None), deps, _no_progress))

    result = store.json(f"{PREFIX}result.json")
    assert "[0] 7.6-8.4 s, speaker unknown: Help! Call 108" in language.prompts[0]
    assert result["transcript"]["attribution"] == ("content" if speakers else "none")
    assert result["transcript"]["utterances"][0]["speaker"] == speakers.get(0, "unknown")
    finding = next(f for f in result["findings"] if f["criterionKey"] == "calls_for_help")
    if credited == "yes":  # the learner said it: sure, with no doubt about the speaker
        assert (finding["outcome"], finding["uncertain"], finding["flags"]) == ("performed", False, [])
    elif credited == "no":
        assert (finding["outcome"], finding["uncertain"]) == ("not_performed", True)
        assert "said_by_other_speaker" in finding["flags"]
    else:  # the model did not say who spoke: it counts, but unsure, and the reason says why
        assert (finding["outcome"], finding["uncertain"], finding["flags"]) == ("performed", True, ["speaker_unattributed"])
        assert "no separate microphone channel" in finding["reason"]


class ScriptedSpeech(FakeSpeech):
    """Answers each transcription with the next answer: the lines to return, or an error to raise."""

    def __init__(self, *answers: list[Utterance] | ModelCallError) -> None:
        self.answers = list(answers)
        self.calls = 0

    async def transcribe(self, audio: Path, duration_s: float, rubric: Any) -> tuple[list[Utterance], UsageRecord]:
        answer = self.answers[self.calls]
        self.calls += 1
        if isinstance(answer, ModelCallError):
            raise answer
        return answer, UsageRecord("transcription", "vertex", "fake", 30, 5, 2.0)


def test_an_empty_transcript_is_asked_for_once_more(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    speech = ScriptedSpeech([], [Utterance(7.6, 8.4, "Help! Call 108")])
    deps = _deps(store, tmp_path, None, speech)
    deps.language = FakeLanguage()
    asyncio.run(pipeline.run_attempt(_request(lane="practice", rubric=_checklist_rubric()), deps, _no_progress))

    result = store.json(f"{PREFIX}result.json")
    assert speech.calls == 2
    assert [line["text"] for line in result["transcript"]["utterances"]] == ["Help! Call 108"]
    assert [record["stage"] for record in result["usage"]] == ["transcription", "transcription", "speech_matching"]
    assert next(f for f in result["findings"] if f["criterionKey"] == "calls_for_help")["outcome"] == "performed"


@pytest.mark.parametrize("second", [[], ModelCallError("timed out")], ids=["empty again", "failing"])
def test_an_empty_transcript_is_asked_for_only_once_more(media: dict[str, Any], tmp_path: Path, second: list[Utterance] | ModelCallError) -> None:
    store = _store_with_video(tmp_path)
    speech = ScriptedSpeech([], second)
    deps = _deps(store, tmp_path, None, speech)
    deps.language = FakeLanguage()
    asyncio.run(pipeline.run_attempt(_request(lane="practice", rubric=_checklist_rubric()), deps, _no_progress))

    result = store.json(f"{PREFIX}result.json")
    assert speech.calls == 2
    assert next(f for f in result["findings"] if f["criterionKey"] == "calls_for_help")["outcome"] == "not_assessable"
    failed = "Speech could not be transcribed; spoken criteria are left for faculty."
    assert (failed in result["warnings"]) == isinstance(second, ModelCallError)


@pytest.mark.parametrize("problem", ["missing", "failing"])
def test_checklist_speech_without_matching_leaves_it_for_review(media: dict[str, Any], tmp_path: Path, problem: str) -> None:
    store = _store_with_video(tmp_path)
    deps = _deps(store, tmp_path, None, FakeSpeech())
    if problem == "failing":
        deps.language = FakeLanguage(fail=True)
    asyncio.run(pipeline.run_attempt(_request(lane="practice", rubric=_checklist_rubric()), deps, _no_progress))

    result = store.json(f"{PREFIX}result.json")
    finding = next(f for f in result["findings"] if f["criterionKey"] == "calls_for_help")
    assert finding["outcome"] == "not_assessable"
    assert "speech_matching_unavailable" in finding["flags"]
    assert result["models"]["language"] is None
    assert result["models"]["speechMatchingUnavailable"]
    if problem == "failing":
        assert any("matched to the checklist by meaning" in warning for warning in result["warnings"])


def test_real_student_video_may_use_the_gemini_api_by_default(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    vision = FakeVision(Placement("google", None, self_hosted=False))
    asyncio.run(pipeline.run_attempt(_request(), _deps(store, tmp_path, vision, FakeSpeech()), _no_progress))
    result = store.json(f"{PREFIX}result.json")
    assert vision.inspections
    assert result["models"]["visionUnavailable"] is None
    findings = {f["criterionKey"]: f for f in result["findings"]}
    assert findings["breathing_checked"]["outcome"] != "not_assessable"


def test_staged_recordings_are_analysed_too(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    vision = FakeVision(Placement("google", None, self_hosted=False))
    asyncio.run(pipeline.run_attempt(_request(subject="staged"), _deps(store, tmp_path, vision, FakeSpeech()), _no_progress))
    assert vision.inspections


def test_dark_recording_asks_to_record_again(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path, brightness=10)
    vision = FakeVision()
    outcome = asyncio.run(pipeline.run_attempt(_request(), _deps(store, tmp_path, vision, FakeSpeech()), _no_progress))
    assert outcome["outcome"] == "quality_failed"
    result = store.json(f"{PREFIX}result.json")
    assert result["quality"]["passed"] is False
    assert "record this attempt again" in result["quality"]["message"]
    assert "findings" not in result
    assert vision.inspections == []


def test_media_only_runs_no_models(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    vision = FakeVision()
    outcome = asyncio.run(pipeline.run_attempt(_request(analysis="media_only"), _deps(store, tmp_path, vision, FakeSpeech()), _no_progress))
    assert outcome["outcome"] == "media_only"
    assert vision.inspections == []
    assert f"{PREFIX}recording.mp4" in store.blobs


def test_failing_model_leaves_criteria_for_faculty(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    outcome = asyncio.run(pipeline.run_attempt(_request(), _deps(store, tmp_path, FakeVision(fail=True), FakeSpeech()), _no_progress))
    assert outcome["outcome"] == "analysed"
    result = store.json(f"{PREFIX}result.json")
    assert any("could not find the steps" in warning for warning in result["warnings"])
    findings = {f["criterionKey"]: f for f in result["findings"]}
    assert findings["breathing_checked"]["outcome"] == "not_assessable"
    assert findings["compression_rate"]["outcome"] == "performed"  # measured in code


# --- Steps pass A did not find ----------------------------------------------------------------


def test_a_step_not_found_is_looked_for_again_over_a_short_recording(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    vision = FakeVision(absent=("compressions",))
    asyncio.run(pipeline.run_attempt(_request(), _deps(store, tmp_path, vision, FakeSpeech()), _no_progress))

    result = store.json(f"{PREFIX}result.json")
    # Three runs over the silent proxy of the whole 40 s, at the inspection rate: pass A's budget of 600 frames allows it.
    assert vision.rechecks == [("compressions", "proxy.mp4", pytest.approx(10.0))] * 3
    steps = {step["stepKey"]: step for step in result["steps"]}
    assert (steps["compressions"]["status"], steps["compressions"]["rechecked"]) == ("absent", True)
    assert steps["aed"]["rechecked"] is False
    findings = {f["criterionKey"]: f for f in result["findings"]}
    hand = findings["hand_position"]
    assert hand["outcome"] == "performed"
    assert hand["uncertain"] is True  # pass A looked for the step and did not see it
    assert hand["flags"] == ["step_rechecked"]
    assert hand["evidence"][0]["startS"] == pytest.approx(2.5)  # times from the start of the recording
    assert hand["reason"] == "The step was not found at first, so the whole recording was inspected. 3 of 3 inspections: performed."
    assert findings["arm_position"]["flags"] == ["step_rechecked", "runs_disagree"]
    assert result["prompts"]["stepRecheck"] == "step-recheck/v3"
    assert [record["stage"] for record in result["usage"]].count("step_recheck") == 3


def test_a_long_recording_is_not_looked_through_again(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    vision = FakeVision(absent=("compressions",))
    asyncio.run(pipeline.run_attempt(_request(), _deps(store, tmp_path, vision, FakeSpeech(), recheck_max_s=30.0), _no_progress))

    result = store.json(f"{PREFIX}result.json")
    assert vision.rechecks == []
    assert "compressions" not in {key for key, _, _ in vision.inspections}
    hand = next(f for f in result["findings"] if f["criterionKey"] == "hand_position")
    assert (hand["outcome"], hand["uncertain"]) == ("not_performed", True)
    assert hand["flags"] == ["step_absent", "critical_not_performed"]
    assert next(step for step in result["steps"] if step["stepKey"] == "compressions")["rechecked"] is False


# --- Models that cannot be reached ------------------------------------------------------------

_STAGES = ["transcription", "speech matching", "step finding", "step inspection"]


def _outage(stage: str) -> ModelCallError:
    return ModelCallError(f"Gemini {stage} failed: 503 UNAVAILABLE", unavailable=True)


def _failing(stage: str, store: FakeStore, tmp_path: Path, error: ModelCallError) -> tuple[pipeline.PipelineDeps, dict[str, Any]]:
    """Dependencies whose model for ``stage`` raises ``error``, with a rubric that needs that stage."""
    if stage == "speech matching":
        deps = _deps(store, tmp_path, None, FakeSpeech())
        deps.language = FakeLanguage(fail=error)
        return deps, _checklist_rubric()
    speech = ScriptedSpeech(error) if stage == "transcription" else FakeSpeech()
    vision = FakeVision(
        fail=error if stage == "step finding" else False,
        failing_inspections={("aed", run): error for run in range(3)} if stage == "step inspection" else None,
    )
    return _deps(store, tmp_path, vision, speech), BLS.model_dump(mode="json", by_alias=True)


@pytest.mark.parametrize("stage", _STAGES)
def test_an_unreachable_model_fails_the_job_when_the_caller_asks(media: dict[str, Any], tmp_path: Path, stage: str) -> None:
    store = _store_with_video(tmp_path)
    deps, rubric = _failing(stage, store, tmp_path, _outage(stage))
    with pytest.raises(pipeline.ModelUnavailableError, match=rf"\({stage}\)"):
        asyncio.run(pipeline.run_attempt(_request(rubric=rubric, deleteOriginal=False, failOnModelOutage=True), deps, _no_progress))
    assert f"{PREFIX}recording.mp4" not in store.blobs  # nothing half done is left behind
    assert f"{PREFIX}result.json" not in store.blobs
    assert UPLOAD in store.blobs  # and the job can run again from the upload


@pytest.mark.parametrize("stage", _STAGES)
def test_otherwise_an_unreachable_model_leaves_its_criteria_for_faculty(media: dict[str, Any], tmp_path: Path, stage: str) -> None:
    store = _store_with_video(tmp_path)
    deps, rubric = _failing(stage, store, tmp_path, _outage(stage))
    assert asyncio.run(pipeline.run_attempt(_request(rubric=rubric), deps, _no_progress))["outcome"] == "analysed"


@pytest.mark.parametrize("stage", _STAGES)
def test_a_model_error_that_is_no_outage_never_fails_the_job(media: dict[str, Any], tmp_path: Path, stage: str) -> None:
    store = _store_with_video(tmp_path)
    deps, rubric = _failing(stage, store, tmp_path, ModelCallError("The model returned output that does not match the schema."))
    assert asyncio.run(pipeline.run_attempt(_request(rubric=rubric, failOnModelOutage=True), deps, _no_progress))["outcome"] == "analysed"


def test_a_step_that_keeps_some_of_its_inspections_is_still_judged(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    vision = FakeVision(failing_inspections={("aed", 0): _outage("step inspection")})
    outcome = asyncio.run(pipeline.run_attempt(_request(failOnModelOutage=True), _deps(store, tmp_path, vision, FakeSpeech()), _no_progress))

    assert outcome["outcome"] == "analysed"
    result = store.json(f"{PREFIX}result.json")
    assert "1 of 18 step inspections failed; the criteria they cover may be left for faculty." in result["warnings"]
    pads = next(f for f in result["findings"] if f["criterionKey"] == "aed_pads_placed")
    assert pads["outcome"] == "performed"
    assert pads["runs"] == ["not_assessable", "performed", "performed"]


def test_unreadable_upload_is_a_quality_failure(media: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = FakeStore()
    store.blobs[UPLOAD] = b"not a video"

    def broken(path: Path, **kwargs: Any) -> MediaInfo:
        msg = "The recording has no video track."
        raise pipeline.MediaError(msg)

    monkeypatch.setattr(pipeline, "probe", broken)
    outcome = asyncio.run(pipeline.run_attempt(_request(), _deps(store, tmp_path, FakeVision(), FakeSpeech()), _no_progress))
    assert outcome["outcome"] == "quality_failed"
    assert outcome["recording_path"] is None
    assert store.deleted == []  # the original stays until a processed copy exists


def test_choppy_upload_fails_the_frame_rate_check(media: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    fake_probe = pipeline.probe

    def browser_recording_at_6_fps(path: Path, *, count_frames: bool = False) -> MediaInfo:
        info = fake_probe(path, count_frames=count_frames)
        if not count_frames:
            return info  # the processed copy: normalise always makes it 30 fps
        return dataclasses.replace(info, fps=1000.0, frame_count=round(info.duration_s * 6))  # variable-rate header

    monkeypatch.setattr(pipeline, "probe", browser_recording_at_6_fps)
    outcome = asyncio.run(pipeline.run_attempt(_request(), _deps(store, tmp_path, FakeVision(), FakeSpeech()), _no_progress))
    assert outcome["outcome"] == "quality_failed"
    checks = {check["key"]: check for check in store.json(f"{PREFIX}result.json")["quality"]["checks"]}
    assert checks["frame_rate"]["passed"] is False
    assert checks["frame_rate"]["value"] == "6 fps"


def test_faces_are_never_blurred_even_when_an_old_rubric_asks(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    uploaded = store.blobs[UPLOAD]
    rubric = BLS.model_dump(mode="json", by_alias=True)
    rubric["capture"]["faceBlur"] = True  # as rubrics stored before blurring was dropped say
    stages: list[str] = []

    async def progress(stage: str) -> None:
        stages.append(stage)

    asyncio.run(pipeline.run_attempt(_request(rubric=rubric), _deps(store, tmp_path, FakeVision(), FakeSpeech()), progress))

    assert not any("blur" in stage.lower() for stage in stages)
    result = store.json(f"{PREFIX}result.json")
    assert "faceBlur" not in result["recording"]
    assert store.blobs[f"{PREFIX}recording.mp4"] == uploaded  # normalising is a copy here: nothing else touched it


def test_ffmpeg_timeout_fails_the_job_instead_of_blaming_the_recording(media: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)

    def too_slow(source: Path, target: Path, *args: Any, **kwargs: Any) -> None:
        msg = "ffmpeg timed out after 900 s."
        raise pipeline.MediaTimeoutError(msg)

    monkeypatch.setattr(pipeline, "normalise", too_slow)
    with pytest.raises(pipeline.MediaTimeoutError):
        asyncio.run(pipeline.run_attempt(_request(), _deps(store, tmp_path, FakeVision(), FakeSpeech()), _no_progress))
    assert f"{PREFIX}result.json" not in store.blobs


@pytest.mark.parametrize("stop", [asyncio.CancelledError, RuntimeError])
def test_stopped_job_removes_what_it_uploaded(media: dict[str, Any], tmp_path: Path, stop: type[BaseException]) -> None:
    store = _store_with_video(tmp_path)

    async def stop_while_measuring(stage: str) -> None:
        if stage == "Measuring":
            assert f"{PREFIX}recording.mp4" in store.blobs  # the processed recording is already uploaded
            raise stop

    with pytest.raises(stop):
        asyncio.run(pipeline.run_attempt(_request(deleteOriginal=False), _deps(store, tmp_path, FakeVision(), FakeSpeech()), stop_while_measuring))
    assert f"{PREFIX}recording.mp4" not in store.blobs
    assert f"{PREFIX}result.json" not in store.blobs
    assert UPLOAD in store.blobs  # the job's input is never deleted


def test_failed_job_keeps_the_processed_recording_when_it_is_the_last_copy(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)

    async def fail_while_measuring(stage: str) -> None:
        if stage == "Measuring":
            msg = "boom"
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError):
        asyncio.run(pipeline.run_attempt(_request(deleteOriginal=True), _deps(store, tmp_path, FakeVision(), FakeSpeech()), fail_while_measuring))
    assert UPLOAD not in store.blobs
    assert f"{PREFIX}recording.mp4" in store.blobs


def test_qcpr_file_is_aligned_and_scored(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    # The mannequin's clock started 5 s after the video: same compressions, 5 s earlier on its clock.
    video_times = pipeline.video_compressions(tmp_path / "upload.mp4").compression_times_s
    assert len(video_times) > 20
    store.blobs[f"{PREFIX}upload/qcpr.csv"] = ("time_s,depth_mm,recoil_complete\n" + "\n".join(f"{t - 5.0:.3f},55,1" for t in video_times)).encode()
    asyncio.run(pipeline.run_attempt(_request(qcprPath=f"{PREFIX}upload/qcpr.csv"), _deps(store, tmp_path, FakeVision(), FakeSpeech()), _no_progress))
    result = store.json(f"{PREFIX}result.json")
    findings = {f["criterionKey"]: f for f in result["findings"]}
    assert result["signals"]["qcpr"] is not None
    assert result["signals"]["qcpr"]["offsetS"] == pytest.approx(5.0, abs=0.06)
    assert findings["compression_depth"]["outcome"] == "performed"
    assert findings["chest_recoil"]["outcome"] == "performed"


def test_clip_job_cuts_and_lists_clips(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    store.blobs[f"{PREFIX}recording.mp4"] = store.blobs.pop(UPLOAD)
    request = ClipJobRequest.model_validate(
        {
            "attemptId": "a-1",
            "storage": {"container": CONTAINER, "recordingPath": f"{PREFIX}recording.mp4", "outputPrefix": f"{PREFIX}clips/"},
            "clips": [{"key": "help_called", "startS": 7.5, "endS": 8.5}, {"key": "late", "startS": 90.0, "endS": 95.0}],
        }
    )
    outcome = asyncio.run(pipeline.run_clips(request, _deps(store, tmp_path), _no_progress))
    manifest = store.json(outcome["result_path"])
    assert manifest["clips"][0] == {"key": "help_called", "path": f"{PREFIX}clips/help_called.mp4", "startS": 5.5, "endS": 10.5}
    assert manifest["clips"][1]["path"] is None
    assert f"{PREFIX}clips/help_called.mp4" in store.blobs


def test_stopped_clip_job_removes_the_clips_it_uploaded(media: dict[str, Any], tmp_path: Path) -> None:
    store = _store_with_video(tmp_path)
    store.blobs[f"{PREFIX}recording.mp4"] = store.blobs.pop(UPLOAD)
    request = ClipJobRequest.model_validate(
        {
            "attemptId": "a-1",
            "storage": {"container": CONTAINER, "recordingPath": f"{PREFIX}recording.mp4", "outputPrefix": f"{PREFIX}clips/"},
            "clips": [{"key": "help_called", "startS": 7.5, "endS": 8.5}, {"key": "breathing", "startS": 2.0, "endS": 3.0}],
        }
    )

    async def cancel_on_second_clip(stage: str) -> None:
        if stage == "Cutting clip 2 of 2":
            assert f"{PREFIX}clips/help_called.mp4" in store.blobs
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(pipeline.run_clips(request, _deps(store, tmp_path), cancel_on_second_clip))
    assert set(store.blobs) == {f"{PREFIX}recording.mp4"}  # the source stays; no clip or manifest is left behind


def test_unsafe_paths_are_rejected() -> None:
    with pytest.raises(ValueError, match="safe blob path"):
        _request(storage={"container": CONTAINER, "recordingPath": "../other/secret.mp4", "outputPrefix": PREFIX})
    with pytest.raises(ValueError, match="end with"):
        _request(storage={"container": CONTAINER, "recordingPath": UPLOAD, "outputPrefix": "org-1/attempts/a-1"})
