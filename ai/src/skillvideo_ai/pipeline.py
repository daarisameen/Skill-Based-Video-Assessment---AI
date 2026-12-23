"""The attempt job: from an uploaded recording to findings, feedback and a stored result.

Order of work, each stage reported through ``progress``:

1. Download the recording and normalise it to H.264/AAC MP4.
2. Store the processed recording (faces are not blurred) and delete the
   original.
3. Quality gate in code: duration, resolution, frame rate, light, sound,
   hands in frame, attempt card. A failed gate ends the job with a request to
   record again; ``media_only`` jobs end here too.
4. Signals in code: compression rate and pauses from video motion, QCPR depth
   and recoil, mat zones.
5. Speech: transcription (asked once more when it returns no lines), then
   speakers from the clip-on microphone's channel, then (for spoken checks
   matched by meaning) which lines say what each check asks for. Without a
   learner's channel, the same call says who said each line from what is
   said (the person doing the procedure, or a patient, parent or examiner).
6. Vision pass A on the silent recording: when each step happens.
7. Vision pass B on each step's silent clip, run several times: whether each
   action is visible, with the interval that shows it. A step pass A did not
   find is looked for again over the whole recording when it is short enough
   (``recheck_max_s``): in a short clip pass A misses steps that run together.
8. Fusion rules in code, then feedback from faculty-written lines.

A model that is unavailable or failing leaves its criteria "not assessable"
for faculty instead of failing the job, so an attempt can always fall back to record-and-review. The caller
can ask otherwise with ``fail_on_model_outage``: then a model that cannot be
reached (an outage, a rate limit, a refused key) fails the job with
:class:`ModelUnavailableError`, so it can be run again later rather than give
a learner a result the model had no part in.
"""

from __future__ import annotations

import asyncio
import tempfile
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from loguru import logger

from skillvideo_ai import prompts
from skillvideo_ai.adapters import ModelCallError, UsageRecord, build_language, build_speech, build_vision
from skillvideo_ai.feedback import build_feedback
from skillvideo_ai.fusion import SPEAKER_UNKNOWN, STEP_ABSENT, STEP_FOUND, FusionInputs, Observation, StepFinding, Utterance, fuse
from skillvideo_ai.media import (
    MediaError,
    MediaInfo,
    MediaTimeoutError,
    MediaToolMissingError,
    cut_clip,
    extract_audio,
    extract_speech_audio,
    iter_frames,
    make_silent_proxy,
    normalise,
    probe,
    read_wav,
)
from skillvideo_ai.models import Analysis, AttemptJobRequest, ClipJobRequest
from skillvideo_ai.quality import QualityCheck, QualityReport, evaluate_quality, frame_luma, needs_audio
from skillvideo_ai.rubric import EvidenceType, MeasureSignal, Rubric
from skillvideo_ai.signals.compression import CompressionAnalysis, analyse_motion_signal
from skillvideo_ai.signals.hands import hand_detector
from skillvideo_ai.signals.markers import DEFAULT_QR_SEARCH_S, MatLayout, MatMapper, QrSighting, count_zone_exits, find_attempt_card, zone_events
from skillvideo_ai.signals.motion import vertical_motion_signal
from skillvideo_ai.signals.qcpr import QcprFormatError, QcprSummary, estimate_offset, parse_qcpr_csv, summarise_qcpr
from skillvideo_ai.speech import (
    ATTRIBUTION_CHANNEL,
    ATTRIBUTION_CONTENT,
    ATTRIBUTION_NONE,
    attribute_speakers,
    attribution_mode,
    match_by_meaning,
    matched_criteria,
    speakers_from_content,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import numpy as np

    from skillvideo_ai.adapters import LanguageModel, SpeechModel, VisionModel
    from skillvideo_ai.config import ClinicalSkillsConfig
    from skillvideo_ai.rubric import Criterion, Step
    from skillvideo_ai.signals.hands import HandDetector
    from skillvideo_ai.storage import BlobStore

    Progress = Callable[[str], Awaitable[None]]

PIPELINE_VERSION = "clinical-skills/1.1"
RESULT_SCHEMA_VERSION = 1
OUTCOME_ANALYSED = "analysed"
OUTCOME_QUALITY_FAILED = "quality_failed"
OUTCOME_MEDIA_ONLY = "media_only"
RECORDING_FILE = "recording.mp4"
RESULT_FILE = "result.json"
# The first stage of every job: it waits here until a slot is free (CLINICAL_SKILLS_MAX_CONCURRENT_JOBS).
WAITING_FOR_WORKER = "Waiting for a free worker"
MAX_SOURCE_FPS = 240.0  # above this an upload's header frame rate is a timebase (e.g. 1000/1), not a frame rate
SCAN_FPS = 2.0
SCAN_FPS_WITH_MAT = 5.0
MOTION_FPS = 15.0
CLIP_PADDING_S = 2.0
MIN_CLIP_S = 2.0
MAX_STEP_FINDING_FRAMES = 600
MAX_INSPECTION_FRAMES = 240
MIN_MODEL_FPS = 0.2
MAX_MODEL_FPS = 24.0
MODEL_CALL_CONCURRENCY = 4
_VIDEO_SUFFIXES = {".webm", ".mp4", ".mov", ".m4v", ".mkv"}

_job_slots: dict[int, asyncio.Semaphore] = {}


class ModelUnavailableError(RuntimeError):
    """A model the job needs could not be reached; the job may be run again later (``fail_on_model_outage``)."""


def _job_slot(limit: int) -> asyncio.Semaphore:
    """One semaphore per limit: heavy media work runs at most ``limit`` jobs at a time per worker."""
    return _job_slots.setdefault(limit, asyncio.Semaphore(max(1, limit)))


@dataclass
class PipelineDeps:
    """What the pipeline uses from outside; tests replace any of it."""

    config: ClinicalSkillsConfig
    store: BlobStore
    vision: VisionModel | None
    vision_unavailable: str | None
    speech: SpeechModel | None
    speech_unavailable: str | None
    hand_detector_factory: Callable[[], HandDetector | None] = lambda: None
    work_dir: Path | None = None
    report_usage: Callable[[UsageRecord], Awaitable[None]] | None = None
    language: LanguageModel | None = None
    language_unavailable: str | None = "No language model is configured."


def build_deps(config: ClinicalSkillsConfig, store: BlobStore) -> PipelineDeps:
    """Production dependencies from configuration."""
    vision, vision_reason = build_vision(config)
    speech, speech_reason = build_speech(config)
    language, language_reason = build_language(config)
    return PipelineDeps(
        config=config,
        store=store,
        vision=vision,
        vision_unavailable=vision_reason,
        speech=speech,
        speech_unavailable=speech_reason,
        hand_detector_factory=lambda: hand_detector(config.hand_model_path or None),
        report_usage=log_model_usage,
        language=language,
        language_unavailable=language_reason,
    )


async def log_model_usage(record: UsageRecord) -> None:
    """Log a model call: stage, model, tokens and time (there is no usage database)."""
    outcome = f"failed: {record.error}" if record.error else "ok"
    logger.info(
        f"[clinical-skills] model call {record.stage} {record.provider}:{record.model} prompt={record.prompt_tokens} output={record.output_tokens} tokens, {record.latency_ms:.0f} ms, {outcome}"
    )


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _suffix(path: str) -> str:
    suffix = PurePosixPath(path).suffix.lower()
    return suffix if suffix in _VIDEO_SUFFIXES else ".bin"


# --- Frame scan: light, hands, attempt card and mat zones in one pass -------------------------


@dataclass
class ScanResult:
    lumas: list[float] = field(default_factory=list)
    hands_per_frame: list[int] | None = None
    attempt_card: QrSighting | None = None
    zone_exits: dict[str, int] | None = None
    warnings: list[str] = field(default_factory=list)


def _zones_used(rubric: Rubric) -> set[str]:
    return {c.measure.zone for c in rubric.criteria if c.measure and c.measure.signal is MeasureSignal.ZONE_EXITS and c.measure.zone}


def scan_frames(recording: Path, rubric: Rubric, detector: HandDetector | None, *, look_for_card: bool) -> ScanResult:
    """One pass over sampled frames for the quality gate and the mat zones."""
    zones = _zones_used(rubric)
    layout = MatLayout.from_spec(rubric.capture.mat) if zones and rubric.capture.mat else None
    result = ScanResult(hands_per_frame=[] if detector else None)
    mapper: MatMapper | None = None
    hand_samples: list[tuple[float, str, tuple[float, float]]] = []
    fps = SCAN_FPS_WITH_MAT if layout else SCAN_FPS
    for time_s, frame in iter_frames(recording, target_fps=fps):
        result.lumas.append(frame_luma(frame))
        if detector is not None:
            points = detector.hand_points(frame)
            result.hands_per_frame.append(len(points))  # type: ignore[union-attr]
            hand_samples.extend((time_s, label, point) for label, point in points)
        if layout is not None and mapper is None:
            mapper = MatMapper.detect(frame, layout)
        if look_for_card and result.attempt_card is None and time_s <= DEFAULT_QR_SEARCH_S:
            result.attempt_card = find_attempt_card([(time_s, frame)])
    if zones:
        if detector is None:
            result.warnings.append("Hand tracking is not installed, so mat zones were not tracked.")
        elif mapper is None:
            result.warnings.append("The capture mat's four corner markers were never all visible, so mat zones were not tracked.")
        else:
            events = zone_events(hand_samples, mapper)
            result.zone_exits = {zone: count_zone_exits(events, zone) for zone in sorted(zones)}
    return result


def _uses_compressions(rubric: Rubric) -> bool:
    signals = {MeasureSignal.COMPRESSION_RATE, MeasureSignal.COMPRESSION_PAUSE, MeasureSignal.COMPRESSION_DEPTH, MeasureSignal.COMPRESSION_RECOIL}
    return any(c.measure and c.measure.signal in signals for c in rubric.criteria)


def video_compressions(recording: Path) -> CompressionAnalysis:
    """Compression timing from vertical motion in the video."""
    times, values = vertical_motion_signal(iter_frames(recording, target_fps=MOTION_FPS))
    return analyse_motion_signal(times, values, source="video_motion")


# --- Vision -----------------------------------------------------------------------------------


@dataclass
class VisionOutput:
    steps: dict[str, StepFinding] | None = None
    runs: list[dict[str, Observation]] = field(default_factory=list)
    clip_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    rechecked: set[str] = field(default_factory=set)  # steps pass A did not find, inspected over the whole recording
    unavailable_reason: str | None = None
    outage: str | None = None  # the stage whose model could not be reached


@dataclass(frozen=True)
class _Inspection:
    """One step's clip to inspect; ``whole`` when it is the whole recording, searched for a step pass A did not find."""

    step: Step
    criteria: list[Criterion]
    clip: Path
    start_s: float
    length_s: float
    fps: float
    whole: bool = False


def _clip_window(finding: StepFinding, duration_s: float) -> tuple[float, float]:
    start = max(0.0, float(finding.start_s or 0.0) - CLIP_PADDING_S)
    end = min(duration_s, float(finding.end_s or 0.0) + CLIP_PADDING_S)
    if end - start < MIN_CLIP_S:
        centre = (start + end) / 2
        start, end = max(0.0, centre - MIN_CLIP_S / 2), min(duration_s, centre + MIN_CLIP_S / 2)
    return start, end


def _model_fps(target: float, duration_s: float, max_frames: int) -> float:
    return max(MIN_MODEL_FPS, min(MAX_MODEL_FPS, target, max_frames / max(duration_s, 1.0)))


def _absolute(observations: dict[str, Observation], offset_s: float) -> dict[str, Observation]:
    return {
        key: replace(
            observation,
            start_s=None if observation.start_s is None else observation.start_s + offset_s,
            end_s=None if observation.end_s is None else observation.end_s + offset_s,
        )
        for key, observation in observations.items()
    }


async def run_vision(
    vision: VisionModel,
    recording: Path,
    info: MediaInfo,
    rubric: Rubric,
    config: ClinicalSkillsConfig,
    work: Path,
    usage: list[UsageRecord],
    warnings: list[str],
    progress: Progress,
) -> VisionOutput:
    """Pass A on the silent proxy, then pass B on each step's silent clip."""
    await progress("Finding the steps")
    proxy = work / "proxy.mp4"
    await asyncio.to_thread(make_silent_proxy, recording, proxy, duration_s=info.duration_s)
    try:
        found, record = await vision.find_steps(proxy, info.duration_s, rubric, _model_fps(config.step_finding_fps, info.duration_s, MAX_STEP_FINDING_FRAMES))
    except ModelCallError as error:
        logger.warning(f"[clinical-skills] Step finding failed: {error}")
        warnings.append("The vision model could not find the steps; criteria it scores are left for faculty.")
        return VisionOutput(unavailable_reason=f"The vision model failed: {error}", outage="step finding" if error.unavailable else None)
    usage.append(record)
    output = VisionOutput(steps={finding.step_key: finding for finding in found})

    await progress("Inspecting each step")
    recheck = 0 < info.duration_s <= config.recheck_max_s
    # A re-check covers the whole recording, as pass A does, so it gets pass A's frame budget: never coarser than the
    # first look, and the full inspection rate when the recording is short.
    whole_fps = _model_fps(config.step_inspection_fps, info.duration_s, MAX_STEP_FINDING_FRAMES)
    jobs: list[_Inspection] = []
    for step in rubric.steps:
        finding = output.steps.get(step.key)  # type: ignore[union-attr]
        criteria = [c for c in rubric.criteria_for_step(step.key) if c.evidence in {EvidenceType.SEEN, EvidenceType.BOTH}]
        if not criteria or finding is None:
            continue
        if finding.status == STEP_ABSENT and recheck:
            # The silent proxy is the whole recording, already sized for the model.
            output.clip_bounds[step.key] = (0.0, info.duration_s)
            output.rechecked.add(step.key)
            jobs.append(_Inspection(step, criteria, proxy, 0.0, info.duration_s, whole_fps, whole=True))
            continue
        if finding.status != STEP_FOUND or finding.start_s is None or finding.end_s is None:
            continue
        start, end = _clip_window(finding, info.duration_s)
        clip = work / f"step-{step.key}.mp4"
        await asyncio.to_thread(cut_clip, recording, clip, start, end, width=640, keep_audio=False)
        output.clip_bounds[step.key] = (start, end)
        jobs.append(_Inspection(step, criteria, clip, start, end - start, _model_fps(config.step_inspection_fps, end - start, MAX_INSPECTION_FRAMES)))
    if output.rechecked:
        await progress("Inspecting each step and looking again for the steps not found")

    runs = max(1, config.inspection_runs)
    output.runs = [{} for _ in range(runs)]
    slots = asyncio.Semaphore(MODEL_CALL_CONCURRENCY)

    async def inspect(job: _Inspection, run: int) -> tuple[int, dict[str, Observation]]:
        async with slots:
            observations, record = await vision.inspect_step(job.clip, job.length_s, rubric, job.step, job.criteria, run, job.fps, whole_recording=job.whole)
        usage.append(record)
        return run, _absolute(observations, job.start_s)

    calls = [(job.step.key, inspect(job, run)) for job in jobs for run in range(runs)]
    failures = 0
    answered: set[str] = set()
    unreachable: set[str] = set()
    for (step_key, _), outcome in zip(calls, await asyncio.gather(*(call for _, call in calls), return_exceptions=True), strict=True):
        if isinstance(outcome, ModelCallError):
            failures += 1
            if outcome.unavailable:
                unreachable.add(step_key)
            logger.warning(f"[clinical-skills] Step inspection failed: {outcome}")
            continue
        if isinstance(outcome, BaseException):
            raise outcome
        run, observations = outcome
        answered.add(step_key)
        output.runs[run].update(observations)
    if failures:
        warnings.append(f"{failures} of {len(calls)} step inspections failed; the criteria they cover may be left for faculty.")
    # A step with some runs answered is still judged; one that lost every run to an unreachable model is an outage.
    if unreachable - answered:
        output.outage = "step inspection"
    return output


# --- Speech -----------------------------------------------------------------------------------


@dataclass
class SpeechOutput:
    utterances: list[Utterance] | None = None
    attribution: str = ATTRIBUTION_NONE
    unavailable_reason: str | None = None
    outage: str | None = None  # the stage whose model could not be reached


async def run_speech(
    speech: SpeechModel,
    recording: Path,
    info: MediaInfo,
    rubric: Rubric,
    audio: tuple[np.ndarray, int] | None,
    learner_channel: int | None,
    work: Path,
    usage: list[UsageRecord],
    warnings: list[str],
    progress: Progress,
) -> SpeechOutput:
    """Transcribe, then attribute speakers by channel when the recording allows it."""
    await progress("Transcribing speech")
    flac = work / "speech.flac"
    await asyncio.to_thread(extract_speech_audio, recording, flac)
    try:
        utterances, record = await speech.transcribe(flac, info.duration_s, rubric)
        if record is not None:
            usage.append(record)
        if not utterances:
            # Only recordings that passed the sound check get here, so a transcript without a single line is more
            # likely a model slip than silence: Gemini once returned none for a 10-minute recording full of talk and
            # all of it the next time. Ask once more.
            logger.info("[clinical-skills] The transcript came back empty; transcribing once more")
            utterances, record = await speech.transcribe(flac, info.duration_s, rubric)
            if record is not None:
                usage.append(record)
    except ModelCallError as error:
        logger.warning(f"[clinical-skills] Transcription failed: {error}")
        warnings.append("Speech could not be transcribed; spoken criteria are left for faculty.")
        return SpeechOutput(unavailable_reason=f"The speech model failed: {error}", outage="transcription" if error.unavailable else None)
    mode = attribution_mode(info, learner_channel)
    if mode == ATTRIBUTION_CHANNEL and audio is not None and learner_channel is not None:
        return SpeechOutput(utterances=attribute_speakers(utterances, audio[0], audio[1], learner_channel), attribution=mode)
    if learner_channel is not None:
        warnings.append("The recording has one audio channel, so the learner's speech could not be told apart from others'.")
    return SpeechOutput(utterances=[replace(u, speaker=SPEAKER_UNKNOWN) for u in utterances], attribution=ATTRIBUTION_NONE)


@dataclass
class MatchingOutput:
    matches: dict[str, list[int]] | None = None  # transcript lines per spoken check matched by meaning
    speakers: dict[int, str] = field(default_factory=dict)  # transcript line -> speaker, judged from what was said
    unavailable_reason: str | None = None
    outage: str | None = None  # the stage whose model could not be reached


async def run_speech_matching(
    deps: PipelineDeps,
    rubric: Rubric,
    speech_output: SpeechOutput,
    usage: list[UsageRecord],
    warnings: list[str],
    progress: Progress,
) -> MatchingOutput:
    """Transcript lines per spoken check matched by meaning, or the reason they are not available."""
    if not matched_criteria(rubric) or not speech_output.utterances:
        return MatchingOutput()
    if deps.language is None:
        return MatchingOutput(unavailable_reason=deps.language_unavailable or "No language model is configured.")
    await progress("Matching what was said to the checklist")
    try:
        found, record = await match_by_meaning(deps.language, rubric, speech_output.utterances)
    except ModelCallError as error:
        logger.warning(f"[clinical-skills] Speech matching failed: {error}")
        warnings.append("What was said could not be matched to the checklist by meaning; only the example phrases counted.")
        return MatchingOutput(unavailable_reason=f"The language model failed: {error}", outage="speech matching" if error.unavailable else None)
    usage.append(record)
    return MatchingOutput(matches=found.matches, speakers=found.speakers)


# --- QCPR -------------------------------------------------------------------------------------


async def load_qcpr(
    store: BlobStore,
    request: AttemptJobRequest,
    compressions: CompressionAnalysis | None,
    warnings: list[str],
) -> QcprSummary | None:
    """Read and align the mannequin's QCPR export; None (with a warning) when it cannot be used."""
    if not request.qcpr_path:
        return None
    try:
        records = parse_qcpr_csv(await store.read_text(request.storage.container, request.qcpr_path))
    except QcprFormatError as error:
        warnings.append(f"The mannequin's QCPR file could not be read ({error}); depth and recoil were not scored.")
        return None
    if not records:
        warnings.append("The mannequin's QCPR file has no compressions; depth and recoil were not scored.")
        return None
    offset = request.qcpr_offset_s
    if offset is None:
        video_times = compressions.compression_times_s if compressions else ()
        offset = estimate_offset(video_times, [record.time_s for record in records])
    if offset is None:
        warnings.append("The mannequin's QCPR data could not be matched to this video; depth and recoil were not scored.")
        return None
    return summarise_qcpr(records, offset_s=offset)


# --- The job ----------------------------------------------------------------------------------


@dataclass
class _Recording:
    path: Path
    info: MediaInfo
    stored_path: str
    original: MediaInfo
    original_deleted: bool


async def _prepare_recording(
    request: AttemptJobRequest,
    deps: PipelineDeps,
    work: Path,
    progress: Progress,
) -> _Recording:
    container = request.storage.container
    await progress("Downloading the recording")
    original = work / f"original{_suffix(request.storage.recording_path)}"
    await deps.store.download(container, request.storage.recording_path, original)

    await progress("Preparing the recording")
    original_info = await asyncio.to_thread(probe, original, count_frames=True)
    normalised = work / "normalised.mp4"
    await asyncio.to_thread(normalise, original, normalised)
    recording = normalised
    info = await asyncio.to_thread(probe, recording)

    stored_path = f"{request.storage.output_prefix}{RECORDING_FILE}"
    try:
        await deps.store.upload_file(container, stored_path, recording, "video/mp4")
    except BaseException:
        await _discard_outputs(request, deps, [stored_path])
        raise
    original_deleted = False
    if request.delete_original and request.storage.recording_path != stored_path:
        await deps.store.delete(container, request.storage.recording_path)
        original_deleted = True
    original.unlink(missing_ok=True)
    return _Recording(path=recording, info=info, stored_path=stored_path, original=original_info, original_deleted=original_deleted)


async def _discard_outputs(request: AttemptJobRequest | ClipJobRequest, deps: PipelineDeps, paths: list[str]) -> None:
    """Best effort: delete what a cancelled or failed job uploaded (callers only learn these paths from a completed job).

    Never deletes the job's input. A failed delete is only logged, so the job's own error is what gets reported.
    """
    for path in dict.fromkeys(paths):
        if path == request.storage.recording_path:
            continue
        try:
            await asyncio.shield(deps.store.delete(request.storage.container, path))
        except Exception as error:
            logger.warning(f"[clinical-skills] Attempt {request.attempt_id}: could not delete {path} after the job stopped: {error}")


def _base_result(request: AttemptJobRequest, deps: PipelineDeps) -> dict[str, Any]:
    rubric = request.rubric
    return {
        "schemaVersion": RESULT_SCHEMA_VERSION,
        "pipelineVersion": PIPELINE_VERSION,
        "attemptId": request.attempt_id,
        "lane": request.lane.value,
        "analysis": request.analysis.value,
        "subject": request.subject.value,
        "rubric": {"skillKey": rubric.skill_key, "version": rubric.version, "reference": rubric.reference, "contentHash": rubric.content_hash()},
        "prompts": {
            "stepFinding": prompts.STEP_FINDING_VERSION,
            "stepInspection": prompts.STEP_INSPECTION_VERSION,
            "stepRecheck": prompts.STEP_RECHECK_VERSION,
            "transcription": prompts.TRANSCRIPTION_VERSION,
            "speechMatching": prompts.SPEECH_MATCHING_VERSION,
        },
        "settings": {
            "inspectionRuns": deps.config.inspection_runs,
            "stepFindingFps": deps.config.step_finding_fps,
            "stepInspectionFps": deps.config.step_inspection_fps,
            "recheckMaxS": deps.config.recheck_max_s,
        },
    }


async def _finish(
    request: AttemptJobRequest,
    deps: PipelineDeps,
    result: dict[str, Any],
    outcome: str,
    recording_path: str | None,
    usage: list[UsageRecord],
    warnings: list[str],
    started: float,
) -> dict[str, Any]:
    result.update(
        {
            "outcome": outcome,
            "usage": [record.to_dict() for record in usage],
            "warnings": warnings,
            "timings": {"totalMs": round((time.perf_counter() - started) * 1000)},
            "createdAt": _now(),
        }
    )
    result_path = f"{request.storage.output_prefix}{RESULT_FILE}"
    await deps.store.upload_json(request.storage.container, result_path, result)
    if deps.report_usage:
        for record in usage:
            await deps.report_usage(record)
    logger.info(f"[clinical-skills] Attempt {request.attempt_id}: {outcome} in {result['timings']['totalMs']} ms")
    return {"attempt_id": request.attempt_id, "outcome": outcome, "result_path": result_path, "recording_path": recording_path}


def _stop_on_outage(request: AttemptJobRequest, stage: str | None) -> None:
    """With ``fail_on_model_outage``, fail as soon as a stage's model could not be reached: the rest would be wasted."""
    if stage and request.fail_on_model_outage:
        msg = f"The AI model could not be reached ({stage}); the job can be run again later."
        raise ModelUnavailableError(msg)


def _gate_info(recording: _Recording) -> MediaInfo:
    """Recording facts for the quality gate: the upload's own frame rate and size, the processed duration.

    The processed copy cannot be judged on these: normalise resamples it to a constant 30 fps and caps its width.
    """
    original, info = recording.original, recording.info
    fps = original.frame_count / info.duration_s if original.frame_count and info.duration_s > 0 else original.fps
    if not 0 < fps <= MAX_SOURCE_FPS:  # no usable rate for the upload: judge the processed copy as before
        fps = info.fps
    return replace(info, fps=fps, width=original.width or info.width, height=original.height or info.height)


def _unreadable_report(error: MediaError) -> QualityReport:
    return QualityReport(
        checks=[
            QualityCheck(
                key="readable",
                passed=False,
                value="unreadable",
                threshold="a playable video",
                message=f"The recording could not be read ({error}). Please record this attempt again.",
            )
        ]
    )


async def run_attempt(request: AttemptJobRequest, deps: PipelineDeps, progress: Progress) -> dict[str, Any]:
    """Process one attempt; returns the fields merged into the job's completed status."""
    started = time.perf_counter()
    rubric = request.rubric
    usage: list[UsageRecord] = []
    warnings: list[str] = []
    result = _base_result(request, deps)
    await progress(WAITING_FOR_WORKER)
    async with _job_slot(deps.config.max_concurrent_jobs):
        with tempfile.TemporaryDirectory(prefix="clinical-skills-", dir=deps.work_dir) as tmp:
            work = Path(tmp)
            try:
                recording = await _prepare_recording(request, deps, work, progress)
            except (MediaToolMissingError, MediaTimeoutError):
                raise
            except MediaError as error:
                result["quality"] = _unreadable_report(error).to_dict()
                return await _finish(request, deps, result, OUTCOME_QUALITY_FAILED, None, usage, warnings, started)
            try:
                info = recording.info
                result["recording"] = {
                    "path": recording.stored_path,
                    "original": recording.original.to_dict(),
                    "processed": info.to_dict(),
                    "originalDeleted": recording.original_deleted,
                }

                await progress("Checking recording quality")
                scan = await asyncio.to_thread(scan_frames, recording.path, rubric, deps.hand_detector_factory(), look_for_card=bool(request.attempt_code))
                warnings.extend(scan.warnings)
                audio: tuple[np.ndarray, int] | None = None
                if info.has_audio and needs_audio(rubric):
                    wav = work / "audio.wav"
                    await asyncio.to_thread(extract_audio, recording.path, wav)
                    audio = await asyncio.to_thread(read_wav, wav)
                quality = evaluate_quality(
                    info=_gate_info(recording),
                    rubric=rubric,
                    lumas=scan.lumas,
                    audio=audio,
                    hands_per_frame=scan.hands_per_frame,
                    attempt_card=scan.attempt_card,
                    expected_card=request.attempt_code,
                )
                result["quality"] = quality.to_dict()
                result["attemptCard"] = {"timeS": round(scan.attempt_card.time_s, 2), "matches": scan.attempt_card.text == request.attempt_code} if scan.attempt_card else None
                if not quality.passed:
                    return await _finish(request, deps, result, OUTCOME_QUALITY_FAILED, recording.stored_path, usage, warnings, started)
                if request.analysis is Analysis.MEDIA_ONLY:
                    return await _finish(request, deps, result, OUTCOME_MEDIA_ONLY, recording.stored_path, usage, warnings, started)

                await progress("Measuring")
                compressions = await asyncio.to_thread(video_compressions, recording.path) if _uses_compressions(rubric) else None
                qcpr = await load_qcpr(deps.store, request, compressions, warnings)
                result["signals"] = {
                    "compressions": compressions.to_dict() if compressions else None,
                    "qcpr": qcpr.to_dict() if qcpr else None,
                    "zoneExits": scan.zone_exits,
                }

                speech_output = SpeechOutput()
                if not needs_audio(rubric):
                    speech_output.unavailable_reason = "No criterion is scored on speech."
                elif not info.has_audio:
                    speech_output.unavailable_reason = "The recording has no sound."
                elif deps.speech is None:
                    speech_output.unavailable_reason = deps.speech_unavailable or "No speech model is configured."
                else:
                    speech_output = await run_speech(
                        deps.speech,
                        recording.path,
                        info,
                        rubric,
                        audio,
                        request.learner_audio_channel,
                        work,
                        usage,
                        warnings,
                        progress,
                    )
                _stop_on_outage(request, speech_output.outage)

                matching = await run_speech_matching(deps, rubric, speech_output, usage, warnings, progress)
                _stop_on_outage(request, matching.outage)
                if speech_output.utterances and speech_output.attribution == ATTRIBUTION_NONE and matching.speakers:
                    # No learner's channel: who said each line comes from what was said.
                    speech_output.utterances = speakers_from_content(speech_output.utterances, matching.speakers)
                    speech_output.attribution = ATTRIBUTION_CONTENT

                vision_output = VisionOutput()
                if deps.vision is None:
                    vision_output.unavailable_reason = deps.vision_unavailable or "No vision model is configured."
                else:
                    vision_output = await run_vision(deps.vision, recording.path, info, rubric, deps.config, work, usage, warnings, progress)
                _stop_on_outage(request, vision_output.outage)

                await progress("Scoring the criteria")
                findings = fuse(
                    FusionInputs(
                        rubric=rubric,
                        duration_s=info.duration_s,
                        steps=vision_output.steps,
                        vision_unavailable_reason=vision_output.unavailable_reason,
                        runs=vision_output.runs,
                        clip_bounds=vision_output.clip_bounds,
                        rechecked_steps=vision_output.rechecked,
                        utterances=speech_output.utterances,
                        speech_unavailable_reason=speech_output.unavailable_reason,
                        speaker_attribution=speech_output.attribution,
                        speech_matches=matching.matches,
                        speech_matching_unavailable_reason=matching.unavailable_reason,
                        compressions=compressions,
                        qcpr=qcpr,
                        zone_exits=scan.zone_exits,
                    )
                )
                result["steps"] = [
                    {"stepKey": s.step_key, "status": s.status, "startS": s.start_s, "endS": s.end_s, "note": s.note, "rechecked": s.step_key in vision_output.rechecked}
                    for s in (vision_output.steps or {}).values()
                ]
                result["transcript"] = (
                    None
                    if speech_output.utterances is None
                    else {
                        "attribution": speech_output.attribution,
                        "utterances": [
                            {"startS": round(u.start_s, 2), "endS": round(u.end_s, 2), "text": u.text, "speaker": u.speaker} | ({"english": u.english} if u.english else {})
                            for u in speech_output.utterances
                        ],
                    }
                )
                result["models"] = {
                    "vision": getattr(deps.vision, "name", None) if vision_output.steps is not None else None,
                    "visionUnavailable": vision_output.unavailable_reason,
                    "speech": getattr(deps.speech, "name", None) if speech_output.utterances is not None else None,
                    "speechUnavailable": speech_output.unavailable_reason,
                    "language": getattr(deps.language, "name", None) if matching.matches is not None else None,
                    "speechMatchingUnavailable": matching.unavailable_reason,
                }
                result["findings"] = [finding.to_dict() for finding in findings]
                result["feedback"] = [item.to_dict() for item in build_feedback(rubric, findings)]
                return await _finish(request, deps, result, OUTCOME_ANALYSED, recording.stored_path, usage, warnings, started)
            except BaseException as error:
                # Keep the processed recording only when it is the last copy and the job failed (rather than was stopped).
                keep_recording = recording.original_deleted and not isinstance(error, asyncio.CancelledError)
                result_path = f"{request.storage.output_prefix}{RESULT_FILE}"
                await _discard_outputs(request, deps, [result_path] if keep_recording else [recording.stored_path, result_path])
                raise


async def run_clips(request: ClipJobRequest, deps: PipelineDeps, progress: Progress) -> dict[str, Any]:
    """Cut each requested interval (with padding and sound) into its own clip for long-term keeping."""
    container, prefix = request.storage.container, request.storage.output_prefix
    await progress(WAITING_FOR_WORKER)
    async with _job_slot(deps.config.max_concurrent_jobs):
        with tempfile.TemporaryDirectory(prefix="clinical-skills-clips-", dir=deps.work_dir) as tmp:
            work = Path(tmp)
            await progress("Downloading the recording")
            source = work / f"source{_suffix(request.storage.recording_path)}"
            await deps.store.download(container, request.storage.recording_path, source)
            info = await asyncio.to_thread(probe, source)
            clips: list[dict[str, Any]] = []
            manifest_path = f"{prefix}clips.json"
            uploaded: list[str] = []
            try:
                for index, spec in enumerate(request.clips, start=1):
                    await progress(f"Cutting clip {index} of {len(request.clips)}")
                    start = max(0.0, spec.start_s - request.padding_s)
                    end = min(info.duration_s, spec.end_s + request.padding_s) if info.duration_s else spec.end_s + request.padding_s
                    if end <= start:
                        clips.append({"key": spec.key, "path": None, "error": "The interval is outside the recording."})
                        continue
                    target = work / f"{spec.key}.mp4"
                    await asyncio.to_thread(cut_clip, source, target, start, end, width=None, keep_audio=True)
                    path = f"{prefix}{spec.key}.mp4"
                    uploaded.append(path)
                    await deps.store.upload_file(container, path, target, "video/mp4")
                    target.unlink(missing_ok=True)
                    clips.append({"key": spec.key, "path": path, "startS": round(start, 2), "endS": round(end, 2)})
                await deps.store.upload_json(container, manifest_path, {"attemptId": request.attempt_id, "clips": clips, "createdAt": _now()})
            except BaseException:
                # Callers record clips only from a completed job, so a stopped job's clips would never be deleted.
                await _discard_outputs(request, deps, [*uploaded, manifest_path])
                raise
            return {"attempt_id": request.attempt_id, "result_path": manifest_path}
