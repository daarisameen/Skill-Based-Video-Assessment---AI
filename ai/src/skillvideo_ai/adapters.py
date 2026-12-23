"""Model adapters: one interface per modality, so models are a configuration change.

Vision adapters answer the two vision passes; speech adapters return timed
utterances; language adapters answer text tasks with JSON (matching speech
to spoken checks by meaning, reading checklists). Each adapter states where
it processes data (``placement``). Every call returns a :class:`UsageRecord`
for latency and cost reporting.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, Protocol

import cv2
from loguru import logger
from pydantic import BaseModel, Field, ValidationError

from skillvideo_ai import prompts
from skillvideo_ai.config import DEFAULT_VISION_MODEL, ModelChoice
from skillvideo_ai.fusion import Observation, StepFinding, Utterance
from skillvideo_ai.media import iter_frames
from skillvideo_ai.privacy import Placement

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from skillvideo_ai.config import ClinicalSkillsConfig
    from skillvideo_ai.rubric import Criterion, Rubric, Step

RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY_S = 2.0
PARSE_ATTEMPTS = 2
INSPECTION_TEMPERATURE = 0.5
CLOCK_SLACK_S = 1.0  # how far past the end a transcript time may be and still count as the end
SELF_HOSTED_MAX_FRAMES_STEP_FINDING = 120
SELF_HOSTED_MAX_FRAMES_INSPECTION = 48
SELF_HOSTED_FRAME_WIDTH = 448
SELF_HOSTED_JPEG_QUALITY = 70
_TRANSIENT_MARKERS = ("429", "resource_exhausted", "rate limit", "503", "unavailable", "deadline", "timeout", "timed out", "500", "internal", "connect")
# The service refused the caller (an expired or wrong key, a project without access): no use trying again at once, but
# the model is just as unusable as during an outage, and will work again once it is fixed.
_ACCESS_MARKERS = ("401", "403", "unauthenticated", "permission_denied", "permission denied", "api key", "api_key")


class ModelCallError(RuntimeError):
    """A model call failed after retries or returned unusable output.

    ``unavailable`` marks a failure to reach or use the model (a timeout, a rate limit, the service down, a refused
    key) rather than an answer it gave: the same call may well work later.
    """

    def __init__(self, message: str, *, unavailable: bool = False) -> None:
        super().__init__(message)
        self.unavailable = unavailable


@dataclass(frozen=True)
class UsageRecord:
    """One model call, for latency and cost reporting."""

    stage: str
    provider: str
    model: str
    prompt_tokens: int
    output_tokens: int
    latency_ms: float
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialise for the job result."""
        return {
            "stage": self.stage,
            "provider": self.provider,
            "model": self.model,
            "promptTokens": self.prompt_tokens,
            "outputTokens": self.output_tokens,
            "latencyMs": round(self.latency_ms),
            "error": self.error,
        }


# --- Structured outputs -----------------------------------------------------------------------


# Gemini reads media time as MM:SS. Asked for plain seconds, it sometimes wrote 1:17.9 as 117.9, so every time past
# the first minute could land outside the recording. Times are therefore asked for, and parsed, as MM:SS.s text.
_START = "Start time as MM:SS.s from the start of the media, for example 01:17.9"
_END = "End time as MM:SS.s from the start of the media"


class StepItem(BaseModel):
    stepKey: str
    status: Literal["found", "absent", "not_visible"]
    start: str | None = Field(default=None, description=_START)
    end: str | None = Field(default=None, description=_END)
    note: str = ""


class StepFindingResponse(BaseModel):
    steps: list[StepItem]


class InspectionItem(BaseModel):
    criterionKey: str
    status: Literal["performed", "not_performed", "cannot_see"]
    start: str | None = Field(default=None, description=_START)
    end: str | None = Field(default=None, description=_END)
    description: str = ""
    view: Literal["clear", "partial", "hidden"] | None = Field(default=None, description="How well the action itself could be seen: clear (all of it), partial (part hidden or out of frame), hidden")


class InspectionResponse(BaseModel):
    observations: list[InspectionItem]


class UtteranceItem(BaseModel):
    start: str = Field(description=_START)
    end: str = Field(description=_END)
    text: str
    english: str = Field(default="", description="The meaning in English when the line is not wholly in English; empty when it is")


class TranscriptionResponse(BaseModel):
    utterances: list[UtteranceItem]


class SpeechMatchItem(BaseModel):
    criterionKey: str
    utteranceIndexes: list[int] = []
    note: str = ""


class LineSpeaker(BaseModel):
    index: int
    speaker: Literal["learner", "other", "unknown"] = "unknown"


class SpeechMatchResponse(BaseModel):
    matches: list[SpeechMatchItem]
    speakers: list[LineSpeaker] = Field(default_factory=list, description="Who said each transcript line, from what is said.")


# --- Interfaces -------------------------------------------------------------------------------


class VisionModel(Protocol):
    name: str
    placement: Placement

    async def find_steps(self, video: Path, duration_s: float, rubric: Rubric, fps: float) -> tuple[list[StepFinding], UsageRecord]:
        """Pass A on the silent proxy of the whole attempt, sampled at ``fps``."""
        ...

    async def inspect_step(
        self,
        clip: Path,
        clip_duration_s: float,
        rubric: Rubric,
        step: Step,
        criteria: list[Criterion],
        run: int,
        fps: float,
        *,
        whole_recording: bool = False,
    ) -> tuple[dict[str, Observation], UsageRecord]:
        """Pass B on one step's silent clip; times are returned relative to the clip.

        ``whole_recording``: the clip is the whole attempt, searched for a step pass A did not find.
        """
        ...


class SpeechModel(Protocol):
    name: str
    placement: Placement

    async def transcribe(self, audio: Path, duration_s: float, rubric: Rubric) -> tuple[list[Utterance], UsageRecord | None]:
        """Timed utterances; speakers are attributed afterwards."""
        ...


class LanguageModel(Protocol):
    name: str
    placement: Placement

    async def complete_json(
        self,
        stage: str,
        system: str,
        prompt: str,
        schema: type[BaseModel],
        attachment: tuple[bytes, str] | None = None,
    ) -> tuple[Any, UsageRecord]:
        """One answer matching ``schema``; ``attachment`` is a file (bytes, MIME type) read together with the prompt."""
        ...


# --- Shared helpers ---------------------------------------------------------------------------


def _is_transient(error: BaseException) -> bool:
    text = f"{type(error).__name__} {error}".lower()
    return isinstance(error, asyncio.TimeoutError) or any(marker in text for marker in _TRANSIENT_MARKERS)


def _is_unavailable(error: BaseException) -> bool:
    """The model could not be reached or used, as opposed to a request it will never accept."""
    text = f"{type(error).__name__} {error}".lower()
    return _is_transient(error) or isinstance(error, OSError) or any(marker in text for marker in _ACCESS_MARKERS)


async def call_with_retries(call: Callable[[], Awaitable[Any]], *, timeout_s: float, what: str) -> Any:
    """Run ``call`` with a timeout, retrying rate limits and transient errors with backoff."""
    last: BaseException | None = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            return await asyncio.wait_for(call(), timeout=timeout_s)
        except ModelCallError:
            raise
        except Exception as error:
            last = error
            if attempt == RETRY_ATTEMPTS or not _is_transient(error):
                break
            delay = RETRY_BASE_DELAY_S * (2 ** (attempt - 1))
            logger.warning(f"[clinical-skills] {what} failed ({error}); retry {attempt}/{RETRY_ATTEMPTS - 1} in {delay:.0f} s")
            await asyncio.sleep(delay)
    msg = f"{what} failed: {last}"
    raise ModelCallError(msg, unavailable=last is not None and _is_unavailable(last)) from last


def _parse(response: Any, schema: type[BaseModel]) -> Any:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema):
        return parsed
    text = getattr(response, "text", None) or ""
    try:
        return schema.model_validate_json(text)
    except ValidationError as error:
        msg = f"The model returned output that does not match {schema.__name__}."
        raise ModelCallError(msg) from error


def clock_seconds(value: str) -> float | None:
    """Seconds from ``SS.s``, ``MM:SS.s`` or ``HH:MM:SS.s``; None when the text is not such a time."""
    parts = value.strip().split(":")
    if not 1 <= len(parts) <= 3:  # noqa: PLR2004 - seconds, minutes, hours
        return None
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return None
    if any(not math.isfinite(n) or n < 0 for n in numbers) or any(n >= 60 for n in numbers[1:]):  # noqa: PLR2004 - minutes and seconds
        return None
    total = 0.0
    for number in numbers:
        total = total * 60 + number
    return total


def _seconds(value: str | None) -> float | None:
    return None if value is None else clock_seconds(value)


def _strip_fences(text: str) -> str:
    """Remove a Markdown code fence some open models put around JSON."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        stripped = stripped.removesuffix("```").strip()
    return stripped


def _tokens(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0
    return int(getattr(usage, "prompt_token_count", 0) or 0), int(getattr(usage, "candidates_token_count", 0) or 0)


def _steps(items: list[StepItem], rubric: Rubric, duration_s: float) -> list[StepFinding]:
    known = {step.key for step in rubric.steps}
    found: dict[str, StepFinding] = {}
    for item in items:
        if item.stepKey not in known or item.stepKey in found:
            continue
        status, start, end = item.status, _seconds(item.start), _seconds(item.end)
        if status == "found" and (start is None or end is None or end < start):
            status, start, end = "not_visible", None, None
        if start is not None and end is not None:
            start, end = max(0.0, min(start, duration_s)), max(0.0, min(end, duration_s))
        found[item.stepKey] = StepFinding(step_key=item.stepKey, status=status, start_s=start, end_s=end, note=item.note)
    return [found.get(step.key) or StepFinding(step_key=step.key, status="not_visible", note="Not reported by the model.") for step in rubric.steps]


def _inspection_prompt(rubric: Rubric, step: Step, criteria: list[Criterion], clip_duration_s: float, *, whole_recording: bool) -> str:
    if whole_recording:
        return prompts.step_recheck_prompt(rubric, step, criteria, clip_duration_s)
    return prompts.step_inspection_prompt(rubric, step, criteria, clip_duration_s)


def _observations(items: list[InspectionItem], criteria: list[Criterion]) -> dict[str, Observation]:
    keys = {criterion.key for criterion in criteria}
    result: dict[str, Observation] = {}
    for item in items:
        if item.criterionKey in keys and item.criterionKey not in result:
            result[item.criterionKey] = Observation(
                criterion_key=item.criterionKey,
                status=item.status,
                start_s=_seconds(item.start),
                end_s=_seconds(item.end),
                description=item.description,
                view=item.view,
            )
    return result


# --- Gemini -----------------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _gemini_client(vertex: bool, project: str, location: str, api_key: str) -> Any:  # noqa: FBT001 - positional for lru_cache
    from google import genai

    if vertex:
        return genai.Client(vertexai=True, project=project, location=location)
    return genai.Client(api_key=api_key)


class GeminiVision:
    """Gemini video understanding with clip frame rates set through ``video_metadata``."""

    def __init__(self, choice: ModelChoice, config: ClinicalSkillsConfig) -> None:
        self._choice = choice
        self._config = config
        vertex = choice.provider == "vertex"
        self.name = str(choice)
        self.placement = Placement(provider=choice.provider, location=config.vertex_location if vertex else None, self_hosted=False)
        self._client = _gemini_client(vertex, config.vertex_project, config.vertex_location, config.google_api_key)

    async def _generate(
        self,
        stage: str,
        video: Path,
        fps: float,
        prompt: str,
        schema: type[BaseModel],
        *,
        temperature: float,
        seed: int,
        low_resolution: bool,
    ) -> tuple[Any, UsageRecord]:
        from google.genai import types

        data = video.read_bytes()
        contents = [
            types.Part(inline_data=types.Blob(data=data, mime_type="video/mp4"), video_metadata=types.VideoMetadata(fps=fps)),
            types.Part(text=prompt),
        ]
        config = types.GenerateContentConfig(
            system_instruction=prompts.OBSERVER_SYSTEM,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=temperature,
            seed=seed,
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW if low_resolution else types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
        )
        started = time.perf_counter()
        prompt_tokens = output_tokens = 0
        for attempt in range(1, PARSE_ATTEMPTS + 1):
            response = await call_with_retries(
                lambda: self._client.aio.models.generate_content(model=self._choice.model, contents=contents, config=config),
                timeout_s=self._config.model_timeout_s,
                what=f"Gemini {stage}",
            )
            used_prompt, used_output = _tokens(response)
            prompt_tokens, output_tokens = prompt_tokens + used_prompt, output_tokens + used_output
            try:
                parsed = _parse(response, schema)
            except ModelCallError:
                if attempt == PARSE_ATTEMPTS:
                    raise
                logger.warning(f"[clinical-skills] Gemini {stage} returned unusable output; asking again")
                continue
            usage = UsageRecord(stage, self._choice.provider, self._choice.model, prompt_tokens, output_tokens, (time.perf_counter() - started) * 1000)
            return parsed, usage
        msg = f"Gemini {stage} returned no usable output."
        raise ModelCallError(msg)

    async def find_steps(self, video: Path, duration_s: float, rubric: Rubric, fps: float) -> tuple[list[StepFinding], UsageRecord]:
        """Pass A: a low frame rate and low media resolution over the whole silent attempt."""
        parsed, usage = await self._generate(
            "step_finding",
            video,
            fps,
            prompts.step_finding_prompt(rubric, duration_s),
            StepFindingResponse,
            temperature=0.0,
            seed=0,
            low_resolution=True,
        )
        return _steps(parsed.steps, rubric, duration_s), usage

    async def inspect_step(
        self,
        clip: Path,
        clip_duration_s: float,
        rubric: Rubric,
        step: Step,
        criteria: list[Criterion],
        run: int,
        fps: float,
        *,
        whole_recording: bool = False,
    ) -> tuple[dict[str, Observation], UsageRecord]:
        """Pass B: a higher frame rate on one step's clip; runs differ by seed."""
        parsed, usage = await self._generate(
            "step_recheck" if whole_recording else "step_inspection",
            clip,
            fps,
            _inspection_prompt(rubric, step, criteria, clip_duration_s, whole_recording=whole_recording),
            InspectionResponse,
            temperature=INSPECTION_TEMPERATURE,
            seed=run + 1,
            low_resolution=False,
        )
        return _observations(parsed.observations, criteria), usage


class GeminiSpeech:
    """Gemini audio transcription with timestamps."""

    def __init__(self, choice: ModelChoice, config: ClinicalSkillsConfig) -> None:
        self._choice = choice
        self._config = config
        vertex = choice.provider == "vertex"
        self.name = str(choice)
        self.placement = Placement(provider=choice.provider, location=config.vertex_location if vertex else None, self_hosted=False)
        self._client = _gemini_client(vertex, config.vertex_project, config.vertex_location, config.google_api_key)

    async def transcribe(self, audio: Path, duration_s: float, rubric: Rubric) -> tuple[list[Utterance], UsageRecord | None]:
        """Transcribe a FLAC file inline."""
        from google.genai import types

        contents = [types.Part.from_bytes(data=audio.read_bytes(), mime_type="audio/flac"), types.Part(text=prompts.transcription_prompt(rubric, duration_s))]
        config = types.GenerateContentConfig(
            system_instruction=prompts.TRANSCRIBER_SYSTEM,
            response_mime_type="application/json",
            response_schema=TranscriptionResponse,
            temperature=0.0,
        )
        started = time.perf_counter()
        response = await call_with_retries(
            lambda: self._client.aio.models.generate_content(model=self._choice.model, contents=contents, config=config),
            timeout_s=self._config.model_timeout_s,
            what="Gemini transcription",
        )
        parsed = _parse(response, TranscriptionResponse)
        prompt_tokens, output_tokens = _tokens(response)
        usage = UsageRecord("transcription", self._choice.provider, self._choice.model, prompt_tokens, output_tokens, (time.perf_counter() - started) * 1000)
        utterances = []
        for item in parsed.utterances:
            text = item.text.strip()
            start_s, end_s = clock_seconds(item.start), clock_seconds(item.end)
            if not text:
                continue
            if start_s is None or start_s > duration_s + CLOCK_SLACK_S:
                # A line timed outside the recording cannot be evidence; keeping it at a made-up time would be worse.
                logger.warning(f"[clinical-skills] Dropped a transcript line timed {item.start!r} in a {duration_s:.1f} s recording")
                continue
            start_s = min(start_s, duration_s)
            end_s = min(duration_s, max(start_s, end_s if end_s is not None else start_s))
            utterances.append(Utterance(start_s=start_s, end_s=end_s, text=text, english=item.english.strip()))
        return utterances, usage


class GeminiLanguage:
    """Gemini for text tasks answered in JSON; it can also read an attached PDF or image."""

    def __init__(self, choice: ModelChoice, config: ClinicalSkillsConfig) -> None:
        self._choice = choice
        self._config = config
        vertex = choice.provider == "vertex"
        self.name = str(choice)
        self.placement = Placement(provider=choice.provider, location=config.vertex_location if vertex else None, self_hosted=False)
        self._client = _gemini_client(vertex, config.vertex_project, config.vertex_location, config.google_api_key)

    async def complete_json(
        self,
        stage: str,
        system: str,
        prompt: str,
        schema: type[BaseModel],
        attachment: tuple[bytes, str] | None = None,
    ) -> tuple[Any, UsageRecord]:
        """Temperature 0; output that does not match ``schema`` is asked for again once."""
        from google.genai import types

        contents = [types.Part.from_bytes(data=attachment[0], mime_type=attachment[1])] if attachment else []
        contents.append(types.Part(text=prompt))
        config = types.GenerateContentConfig(system_instruction=system, response_mime_type="application/json", response_schema=schema, temperature=0.0)
        started = time.perf_counter()
        prompt_tokens = output_tokens = 0
        for attempt in range(1, PARSE_ATTEMPTS + 1):
            response = await call_with_retries(
                lambda: self._client.aio.models.generate_content(model=self._choice.model, contents=contents, config=config),
                timeout_s=self._config.model_timeout_s,
                what=f"Gemini {stage}",
            )
            used_prompt, used_output = _tokens(response)
            prompt_tokens, output_tokens = prompt_tokens + used_prompt, output_tokens + used_output
            try:
                parsed = _parse(response, schema)
            except ModelCallError:
                if attempt == PARSE_ATTEMPTS:
                    raise
                logger.warning(f"[clinical-skills] Gemini {stage} returned unusable output; asking again")
                continue
            return parsed, UsageRecord(stage, self._choice.provider, self._choice.model, prompt_tokens, output_tokens, (time.perf_counter() - started) * 1000)
        msg = f"Gemini {stage} returned no usable output."
        raise ModelCallError(msg)


# --- Self-hosted (OpenAI-compatible, e.g. vLLM) -----------------------------------------------


def _frame_parts(video: Path, *, max_frames: int, duration_s: float) -> list[dict[str, Any]]:
    fps = min(4.0, max_frames / max(duration_s, 1.0))
    parts: list[dict[str, Any]] = []
    for time_s, frame in iter_frames(video, target_fps=fps, max_width=SELF_HOSTED_FRAME_WIDTH):
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, SELF_HOSTED_JPEG_QUALITY])
        if not ok:
            continue
        parts.append({"type": "text", "text": f"t={prompts.clock(time_s)}"})
        parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")}})
        if len(parts) >= 2 * max_frames:
            break
    return parts


class SelfHostedVision:
    """A self-hosted vision-language model behind an OpenAI-compatible API, fed timestamped frames."""

    def __init__(self, choice: ModelChoice, config: ClinicalSkillsConfig) -> None:
        from openai import AsyncOpenAI

        self._choice = choice
        self._config = config
        self.name = str(choice)
        self.placement = Placement(provider="selfhosted", location=None, self_hosted=True)
        self._client = AsyncOpenAI(base_url=config.self_hosted_url, api_key=config.self_hosted_api_key or "not-needed")

    async def _ask(self, stage: str, video: Path, duration_s: float, max_frames: int, prompt: str, schema: type[BaseModel], temperature: float) -> tuple[Any, UsageRecord]:
        frames = await asyncio.to_thread(_frame_parts, video, max_frames=max_frames, duration_s=duration_s)
        schema_hint = json.dumps(schema.model_json_schema())
        content = [{"type": "text", "text": f"{prompt}\n\nThe frames follow, each after its time. Reply with JSON only, matching this schema: {schema_hint}"}, *frames]
        started = time.perf_counter()
        prompt_tokens = output_tokens = 0
        for attempt in range(1, PARSE_ATTEMPTS + 1):
            response = await call_with_retries(
                lambda: self._client.chat.completions.create(
                    model=self._choice.model,
                    messages=[{"role": "system", "content": prompts.OBSERVER_SYSTEM}, {"role": "user", "content": content}],
                    temperature=temperature,
                    response_format={"type": "json_object"},
                ),
                timeout_s=self._config.model_timeout_s,
                what=f"self-hosted {stage}",
            )
            usage_data = getattr(response, "usage", None)
            prompt_tokens += int(getattr(usage_data, "prompt_tokens", 0) or 0)
            output_tokens += int(getattr(usage_data, "completion_tokens", 0) or 0)
            text = response.choices[0].message.content or ""
            try:
                parsed = schema.model_validate_json(_strip_fences(text))
            except ValidationError as error:
                if attempt == PARSE_ATTEMPTS:
                    msg = f"The self-hosted model returned output that does not match {schema.__name__}."
                    raise ModelCallError(msg) from error
                logger.warning(f"[clinical-skills] Self-hosted {stage} returned unusable output; asking again")
                continue
            return parsed, UsageRecord(stage, "selfhosted", self._choice.model, prompt_tokens, output_tokens, (time.perf_counter() - started) * 1000)
        msg = f"Self-hosted {stage} returned no usable output."
        raise ModelCallError(msg)

    async def find_steps(self, video: Path, duration_s: float, rubric: Rubric, fps: float) -> tuple[list[StepFinding], UsageRecord]:  # noqa: ARG002
        """Pass A on frames sampled from the whole attempt (frame count capped for the context window)."""
        parsed, usage = await self._ask(
            "step_finding",
            video,
            duration_s,
            SELF_HOSTED_MAX_FRAMES_STEP_FINDING,
            prompts.step_finding_prompt(rubric, duration_s),
            StepFindingResponse,
            0.0,
        )
        return _steps(parsed.steps, rubric, duration_s), usage

    async def inspect_step(
        self,
        clip: Path,
        clip_duration_s: float,
        rubric: Rubric,
        step: Step,
        criteria: list[Criterion],
        run: int,  # noqa: ARG002
        fps: float,  # noqa: ARG002
        *,
        whole_recording: bool = False,
    ) -> tuple[dict[str, Observation], UsageRecord]:
        """Pass B on denser frames from one step's clip."""
        parsed, usage = await self._ask(
            "step_recheck" if whole_recording else "step_inspection",
            clip,
            clip_duration_s,
            SELF_HOSTED_MAX_FRAMES_STEP_FINDING if whole_recording else SELF_HOSTED_MAX_FRAMES_INSPECTION,
            _inspection_prompt(rubric, step, criteria, clip_duration_s, whole_recording=whole_recording),
            InspectionResponse,
            INSPECTION_TEMPERATURE,
        )
        return _observations(parsed.observations, criteria), usage


class SelfHostedLanguage:
    """A self-hosted model behind an OpenAI-compatible API for text tasks; it can read an attached image, not a PDF."""

    def __init__(self, choice: ModelChoice, config: ClinicalSkillsConfig) -> None:
        from openai import AsyncOpenAI

        self._choice = choice
        self._config = config
        self.name = str(choice)
        self.placement = Placement(provider="selfhosted", location=None, self_hosted=True)
        self._client = AsyncOpenAI(base_url=config.self_hosted_url, api_key=config.self_hosted_api_key or "not-needed")

    async def complete_json(
        self,
        stage: str,
        system: str,
        prompt: str,
        schema: type[BaseModel],
        attachment: tuple[bytes, str] | None = None,
    ) -> tuple[Any, UsageRecord]:
        """Temperature 0 with a JSON-object response; output that does not match ``schema`` is asked for again once."""
        content: list[dict[str, Any]] = [{"type": "text", "text": f"{prompt}\n\nReply with JSON only, matching this schema: {json.dumps(schema.model_json_schema())}"}]
        if attachment:
            data, mime_type = attachment
            if not mime_type.startswith("image/"):
                msg = "The self-hosted model reads text and images only."
                raise ModelCallError(msg)
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime_type};base64," + base64.b64encode(data).decode("ascii")}})
        started = time.perf_counter()
        prompt_tokens = output_tokens = 0
        for attempt in range(1, PARSE_ATTEMPTS + 1):
            response = await call_with_retries(
                lambda: self._client.chat.completions.create(
                    model=self._choice.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
                    temperature=0.0,
                    response_format={"type": "json_object"},
                ),
                timeout_s=self._config.model_timeout_s,
                what=f"self-hosted {stage}",
            )
            usage_data = getattr(response, "usage", None)
            prompt_tokens += int(getattr(usage_data, "prompt_tokens", 0) or 0)
            output_tokens += int(getattr(usage_data, "completion_tokens", 0) or 0)
            try:
                parsed = schema.model_validate_json(_strip_fences(response.choices[0].message.content or ""))
            except ValidationError as error:
                if attempt == PARSE_ATTEMPTS:
                    msg = f"The self-hosted model returned output that does not match {schema.__name__}."
                    raise ModelCallError(msg) from error
                logger.warning(f"[clinical-skills] Self-hosted {stage} returned unusable output; asking again")
                continue
            return parsed, UsageRecord(stage, "selfhosted", self._choice.model, prompt_tokens, output_tokens, (time.perf_counter() - started) * 1000)
        msg = f"Self-hosted {stage} returned no usable output."
        raise ModelCallError(msg)


# --- Local Whisper ----------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _whisper_model(size: str) -> Any:
    import whisper

    return whisper.load_model(size)


class WhisperSpeech:
    """Local Whisper on this server: no recording leaves the machine."""

    def __init__(self, choice: ModelChoice) -> None:
        self._size = choice.model or "small"
        self.name = str(choice)
        self.placement = Placement(provider="whisper", location=None, self_hosted=True)

    async def transcribe(self, audio: Path, duration_s: float, rubric: Rubric) -> tuple[list[Utterance], UsageRecord | None]:  # noqa: ARG002
        """Segment-level timestamps from Whisper."""
        started = time.perf_counter()

        def _run() -> list[dict[str, Any]]:
            result = _whisper_model(self._size).transcribe(str(audio), fp16=False, temperature=0.0, condition_on_previous_text=False)
            return list(result.get("segments") or [])

        segments = await asyncio.to_thread(_run)
        utterances = [Utterance(start_s=float(s["start"]), end_s=float(s["end"]), text=str(s.get("text", "")).strip()) for s in segments if str(s.get("text", "")).strip()]
        return utterances, UsageRecord("transcription", "whisper", self._size, 0, 0, (time.perf_counter() - started) * 1000)


# --- Factories --------------------------------------------------------------------------------


def _gemini_choice(choice: ModelChoice, config: ClinicalSkillsConfig) -> tuple[ModelChoice | None, str | None]:
    """Where a Gemini choice runs: Vertex AI when it is set up, else the Gemini API with the same model."""
    if choice.provider == "vertex":
        if config.vertex_project:
            return choice, None
        if config.google_api_key:
            return ModelChoice(provider="google", model=choice.model), None
        return None, "Vertex AI is not configured (CLINICAL_SKILLS_VERTEX_PROJECT)."
    if not config.google_api_key:
        return None, "GOOGLE_API_KEY is not set."
    return choice, None


def build_vision(config: ClinicalSkillsConfig) -> tuple[VisionModel | None, str | None]:
    """The configured vision adapter, or None with the reason it is unavailable."""
    choice = config.vision
    if choice.provider == "none":
        return None, "Vision passes are switched off."
    if choice.provider in {"vertex", "google"}:
        gemini, why = _gemini_choice(choice, config)
        return (GeminiVision(gemini, config), None) if gemini else (None, why)
    if choice.provider == "selfhosted":
        if not config.self_hosted_url:
            return None, "CLINICAL_SKILLS_SELF_HOSTED_URL is not set."
        return SelfHostedVision(choice, config), None
    return None, f"Unknown vision provider '{choice.provider}'."


def build_speech(config: ClinicalSkillsConfig) -> tuple[SpeechModel | None, str | None]:
    """The configured speech adapter, or None with the reason it is unavailable."""
    choice = config.speech
    if choice.provider == "none":
        return None, "Transcription is switched off."
    if choice.provider == "whisper":
        return WhisperSpeech(choice), None
    if choice.provider in {"vertex", "google"}:
        gemini, why = _gemini_choice(choice, config)
        return (GeminiSpeech(gemini, config), None) if gemini else (None, why)
    return None, f"Unknown speech provider '{choice.provider}'."


def build_language(config: ClinicalSkillsConfig) -> tuple[LanguageModel | None, str | None]:
    """The language adapter, or None with the reason it is unavailable. It uses the vision model's provider and model."""
    choice = config.vision
    if choice.provider == "none":
        return None, "The language model is switched off together with the vision passes."
    if choice.provider in {"vertex", "google"}:
        gemini, why = _gemini_choice(choice, config)
        return (GeminiLanguage(gemini, config), None) if gemini else (None, why)
    if choice.provider == "selfhosted":
        if not config.self_hosted_url:
            return None, "CLINICAL_SKILLS_SELF_HOSTED_URL is not set."
        return SelfHostedLanguage(choice, config), None
    return None, f"Unknown language provider '{choice.provider}'."


def build_checklist_language(config: ClinicalSkillsConfig) -> tuple[LanguageModel | None, str | None]:
    """The language model for reading checklists.

    When the configured provider is not set up (for example Vertex AI without a project, or a self-hosted model
    without its URL) it falls back to the Gemini API with GOOGLE_API_KEY and the same Gemini model.
    """
    language, reason = build_language(config)
    if language is not None or config.vision.provider == "none" or not config.google_api_key:
        return language, reason
    gemini = config.vision.provider in {"vertex", "google"} and config.vision.model
    model = config.vision.model if gemini else ModelChoice.parse(DEFAULT_VISION_MODEL).model
    return GeminiLanguage(ModelChoice(provider="google", model=model), config), None
