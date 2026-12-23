"""Model adapters: times come back as MM:SS text and are read as seconds."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from skillvideo_ai import adapters, prompts
from skillvideo_ai.adapters import (
    GeminiSpeech,
    InspectionItem,
    ModelCallError,
    StepItem,
    TranscriptionResponse,
    UtteranceItem,
    _observations,
    _steps,
    call_with_retries,
    clock_seconds,
)
from skillvideo_ai.config import ClinicalSkillsConfig, ModelChoice
from skillvideo_ai.rubric import load_bundled_rubric

if TYPE_CHECKING:
    from pathlib import Path

BLS = load_bundled_rubric("bls-adult-mannequin.v1")


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("01:17.9", 77.9),
        ("1:17.9", 77.9),
        ("00:05", 5.0),
        ("77.9", 77.9),
        ("75:00.0", 4500.0),
        ("1:02:03.5", 3723.5),
        (" 02:00 ", 120.0),
    ],
)
def test_clock_seconds_reads_media_times(text: str, seconds: float) -> None:
    assert clock_seconds(text) == pytest.approx(seconds)


@pytest.mark.parametrize("text", ["", "abc", "01:60", "1:2:3:4", "-1", "01:-5", "nan", "inf", "1:nan"])
def test_clock_seconds_refuses_what_is_not_a_time(text: str) -> None:
    assert clock_seconds(text) is None


@pytest.mark.parametrize(("seconds", "text"), [(0.0, "00:00.0"), (5.04, "00:05.0"), (77.94, "01:17.9"), (59.96, "01:00.0"), (-1.0, "00:00.0")])
def test_prompt_clock_matches_what_the_parser_reads(seconds: float, text: str) -> None:
    assert prompts.clock(seconds) == text
    assert clock_seconds(text) == pytest.approx(max(0.0, round(seconds, 1)))


def test_prompts_ask_for_mm_ss_times() -> None:
    step = BLS.steps[0]
    criteria = [c for c in BLS.criteria if c.step_key == step.key and c.visual is not None]
    assert "01:53.1 (MM:SS.s)" in prompts.step_finding_prompt(BLS, 113.07)
    assert "00:00.0 to 01:41.1" in prompts.step_inspection_prompt(BLS, step, criteria, 101.07)
    assert "01:53.1 (MM:SS.s)" in prompts.transcription_prompt(BLS, 113.07)


def test_the_recheck_prompt_does_not_say_the_video_shows_the_step() -> None:
    step = next(step for step in BLS.steps if step.key == "compressions")
    criteria = [c for c in BLS.criteria if c.step_key == step.key and c.visual is not None]
    prompt = prompts.step_recheck_prompt(BLS, step, criteria, 37.2)
    assert "shows the step" not in prompt
    assert "did not find the step 'Chest compressions'" in prompt
    assert "00:00.0 to 00:37.2" in prompt
    assert all(f"criterionKey={c.key}:" in prompt for c in criteria)


class ConnectError(Exception):
    """Named like httpx's error for a connection that could not be made."""


@pytest.mark.parametrize(
    ("error", "calls", "unavailable"),
    [
        (RuntimeError("503 UNAVAILABLE. The model is overloaded."), 3, True),
        (RuntimeError("429 RESOURCE_EXHAUSTED"), 3, True),
        (TimeoutError(), 3, True),
        (ConnectError("All connection attempts failed"), 3, True),
        # A refused key does not pass by asking again at once, but the model is as unusable as in an outage.
        (RuntimeError("400 INVALID_ARGUMENT. API key not valid. Please pass a valid API key."), 1, True),
        (RuntimeError("403 PERMISSION_DENIED"), 1, True),
        # A request the model will never accept is no outage.
        (RuntimeError("400 INVALID_ARGUMENT. Request contains an invalid argument."), 1, False),
    ],
)
def test_a_failed_call_says_whether_the_model_was_unavailable(monkeypatch: pytest.MonkeyPatch, error: Exception, calls: int, unavailable: bool) -> None:  # noqa: FBT001
    monkeypatch.setattr(adapters, "RETRY_BASE_DELAY_S", 0.0)
    made: list[int] = []

    async def call() -> None:
        made.append(1)
        raise error

    with pytest.raises(ModelCallError) as failure:
        asyncio.run(call_with_retries(call, timeout_s=5.0, what="Gemini step_finding"))
    assert len(made) == calls
    assert failure.value.unavailable is unavailable


def test_unusable_output_is_no_outage() -> None:
    with pytest.raises(ModelCallError) as failure:
        adapters._parse(SimpleNamespace(parsed=None, text="not json"), TranscriptionResponse)
    assert failure.value.unavailable is False


def test_step_and_inspection_times_past_a_minute_are_read_as_mm_ss() -> None:
    step = BLS.steps[-1]
    found = {f.step_key: f for f in _steps([StepItem(stepKey=step.key, status="found", start="01:17.9", end="01:23.0")], BLS, 120.0)}
    assert (found[step.key].start_s, found[step.key].end_s) == pytest.approx((77.9, 83.0))

    criterion = next(c for c in BLS.criteria if c.visual is not None)
    seen = _observations([InspectionItem(criterionKey=criterion.key, status="performed", start="01:17.9", end="01:21.7")], [criterion])
    assert (seen[criterion.key].start_s, seen[criterion.key].end_s) == pytest.approx((77.9, 81.7))


def test_unreadable_step_times_make_the_step_not_visible() -> None:
    step = BLS.steps[0]
    found = {f.step_key: f for f in _steps([StepItem(stepKey=step.key, status="found", start="soon", end="01:00")], BLS, 120.0)}
    assert found[step.key].status == "not_visible"
    assert found[step.key].start_s is None


class _FakeModels:
    def __init__(self, response: object) -> None:
        self._response = response

    async def generate_content(self, **_: object) -> object:
        return self._response


def _speech(items: list[UtteranceItem]) -> GeminiSpeech:
    speech = GeminiSpeech.__new__(GeminiSpeech)
    speech._choice = ModelChoice(provider="google", model="fake")
    speech._config = ClinicalSkillsConfig()
    response = SimpleNamespace(parsed=TranscriptionResponse(utterances=items), usage_metadata=None)
    speech._client = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels(response)))
    return speech


def test_transcription_reads_mm_ss_and_drops_lines_timed_after_the_recording(tmp_path: Path) -> None:
    audio = tmp_path / "audio.flac"
    audio.write_bytes(b"fLaC")
    speech = _speech(
        [
            UtteranceItem(start="00:00.3", end="00:05.4", text="Hello, I'm Asha."),
            UtteranceItem(start="01:36.1", end="01:41.4", text=" My hands are clean. "),
            UtteranceItem(start="01:52.8", end="01:55.0", text="Thank you."),  # ends after the recording: clamped
            UtteranceItem(start="02:16.2", end="02:20.0", text="Not in this recording."),
            UtteranceItem(start="later", end="01:00", text="Untimed."),
            UtteranceItem(start="00:10", end="00:11", text="  "),
        ]
    )
    utterances, _ = asyncio.run(speech.transcribe(audio, 113.07, BLS))
    assert [(u.start_s, u.end_s, u.text) for u in utterances] == [
        (pytest.approx(0.3), pytest.approx(5.4), "Hello, I'm Asha."),
        (pytest.approx(96.1), pytest.approx(101.4), "My hands are clean."),
        (pytest.approx(112.8), pytest.approx(113.07), "Thank you."),
    ]


def test_inspection_says_how_well_the_action_could_be_seen() -> None:
    criteria = [c for c in BLS.criteria if c.visual is not None][:2]
    seen = _observations(
        [
            InspectionItem(criterionKey=criteria[0].key, status="performed", start="00:10", end="00:12", view="partial"),
            InspectionItem(criterionKey=criteria[1].key, status="performed", start="00:20", end="00:22"),
        ],
        criteria,
    )
    assert (seen[criteria[0].key].view, seen[criteria[1].key].view) == ("partial", None)


def test_transcription_keeps_the_english_meaning_of_other_languages(tmp_path: Path) -> None:
    audio = tmp_path / "audio.flac"
    audio.write_bytes(b"fLaC")
    speech = _speech(
        [
            UtteranceItem(start="00:01", end="00:03", text="Aapka naam kya hai?", english=" What is your name? "),
            UtteranceItem(start="00:04", end="00:06", text="I am going to clean your arm."),
        ]
    )
    utterances, _ = asyncio.run(speech.transcribe(audio, 30.0, BLS))
    assert [(u.text, u.english) for u in utterances] == [("Aapka naam kya hai?", "What is your name?"), ("I am going to clean your arm.", "")]
