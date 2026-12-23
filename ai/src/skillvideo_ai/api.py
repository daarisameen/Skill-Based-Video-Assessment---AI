"""FastAPI router for clinical-skills recordings.

The raw pipeline API, as the AI service of the original multi-user system
exposed it. There is no login: the service listens on 127.0.0.1 by default.
The app API (:mod:`skillvideo_ai.app_api`) is what the web app and the CLI
use; it runs the same jobs. A job only touches files in the configured
container, so a request cannot reach other files.

- POST /clinical-skills/jobs                  process an attempt -> 202 {jobId}
- GET  /clinical-skills/jobs/{job_id}         poll; resultPath once completed, errorCode when a retry may work
- POST /clinical-skills/jobs/{job_id}/cancel  stop a job
- POST /clinical-skills/clips                 cut evidence clips to keep -> 202 {jobId}
- POST /clinical-skills/rubrics/validate      check a rubric and get its content hash
- POST /clinical-skills/rubrics/from-checklist  turn a checklist file into a rubric (language model)
- POST /clinical-skills/feedback/draft        draft feedback on a reviewed attempt, for faculty to edit
- POST /clinical-skills/competencies/check    check that competency codes describe the skills they are mapped to
- GET  /clinical-skills/rubric-templates      bundled draft rubrics
- GET  /clinical-skills/rubric-templates/{name}
"""

from __future__ import annotations

import base64
import binascii
import re
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Body, Depends, HTTPException, status
from loguru import logger
from pydantic import ValidationError

from skillvideo_ai.adapters import LanguageModel, ModelCallError, build_checklist_language
from skillvideo_ai.checklist import (
    MAX_CHECKLIST_BYTES,
    MAX_CONTEXT_BYTES,
    ChecklistError,
    build_rubrics,
    read_checklist_file,
    read_checklists,
    read_context_files,
)
from skillvideo_ai.competency import CompetencyItem, check_competencies
from skillvideo_ai.config import ClinicalSkillsConfig, load_config
from skillvideo_ai.feedback_draft import draft_feedback
from skillvideo_ai.media import MediaToolMissingError
from skillvideo_ai.models import (
    ATTEMPT_JOB_TASK_TYPE,
    CLIP_JOB_TASK_TYPE,
    AttemptJobRequest,
    ChecklistRubric,
    ChecklistRubricRequest,
    ChecklistRubricResponse,
    ClipJobRequest,
    CompetencyCheckRequest,
    CompetencyCheckResponse,
    CompetencyCheckResult,
    FeedbackDraftItem,
    FeedbackDraftRequest,
    FeedbackDraftResponse,
    JobAccepted,
    JobCancelResponse,
    JobStatusResponse,
    RubricValidationResponse,
    StorageRef,
)
from skillvideo_ai.pipeline import ModelUnavailableError, PipelineDeps, build_deps, log_model_usage, run_attempt, run_clips
from skillvideo_ai.prompts import COMPETENCY_CHECK_VERSION
from skillvideo_ai.rubric import RUBRICS_DIR, Rubric, load_bundled_rubric
from skillvideo_ai.settings import get_settings
from skillvideo_ai.status import ACTIVE_JOB_STATUSES, TERMINAL_JOB_STATUSES, StatusStore, cancel_job, detail_text, effective_job_status, run_tracked_job, status_update
from skillvideo_ai.storage import build_store

ERROR_MODEL_UNAVAILABLE = "model_unavailable"
ERROR_INTERRUPTED = "interrupted"
_TASK_TYPES = (ATTEMPT_JOB_TASK_TYPE, CLIP_JOB_TASK_TYPE)
_TEMPLATE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*(?:\.v[0-9]+)?$")

router = APIRouter(prefix="/clinical-skills", tags=["Clinical Skills"])


def get_clinical_skills_config() -> ClinicalSkillsConfig:
    """Configuration dependency (overridden in tests)."""
    return load_config()


def get_pipeline_deps(config: Annotated[ClinicalSkillsConfig, Depends(get_clinical_skills_config)]) -> PipelineDeps:
    """Production pipeline dependencies (overridden in tests)."""
    return build_deps(config, build_store(get_settings()))


def get_language_model(config: Annotated[ClinicalSkillsConfig, Depends(get_clinical_skills_config)]) -> LanguageModel:
    """The language model for checklist reading (overridden in tests); 503 when none is configured."""
    language, reason = build_checklist_language(config)
    if language is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=f"No language model is available to read checklists: {reason}")
    return language


def get_feedback_language_model(config: Annotated[ClinicalSkillsConfig, Depends(get_clinical_skills_config)]) -> LanguageModel | None:
    """The language model that reads checklists, for feedback drafts (overridden in tests); None when none is set up.

    Without it the rules write the draft, so a missing model never refuses the request.
    """
    language, reason = build_checklist_language(config)
    if language is None:
        logger.info(f"[clinical-skills] Feedback drafts are written by the rules: {reason}")
    return language


def _check_container(storage: StorageRef, config: ClinicalSkillsConfig) -> None:
    if storage.container != config.blob_container:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Recordings must be in the '{config.blob_container}' container.")


def _user_error(error: BaseException) -> str:
    if isinstance(error, MediaToolMissingError):
        return "The media tools are not installed on this server."
    return f"{type(error).__name__}: {error}"[:500]


def _error_code(job: dict[str, Any], job_status: str, error: str | None) -> str | None:
    """Why a failed job may succeed if run again, for the caller to decide on a retry; None for any other failure."""
    if job_status != "failed":
        return None
    if str(job.get("status") or "started") in ACTIVE_JOB_STATUSES:
        return ERROR_INTERRUPTED  # still marked running, but reported failed because it stopped making progress
    if (error or "").startswith(f"{ModelUnavailableError.__name__}:"):
        return ERROR_MODEL_UNAVAILABLE
    return None


async def _queue(
    task_type: str,
    attempt_id: str,
    status_store: StatusStore,
    background_tasks: BackgroundTasks,
    work: Any,
) -> JobAccepted:
    job_id = f"job_csk_{uuid.uuid4().hex[:12]}"
    base = {"task_type": task_type, "attempt_id": attempt_id}
    await status_store.set_async(job_id, {**base, "status": "started", "detail": "Queued"})
    background_tasks.add_task(run_tracked_job, job_id, status_store, base, work, _user_error)
    logger.info(f"[clinical-skills] Queued {task_type} job {job_id} for attempt {attempt_id}")
    return JobAccepted(job_id=job_id)


@router.post("/jobs", response_model=JobAccepted, response_model_by_alias=True, status_code=status.HTTP_202_ACCEPTED, summary="Process a recorded attempt")
async def api_start_attempt_job(
    request: AttemptJobRequest,
    background_tasks: BackgroundTasks,
    status_store: Annotated[StatusStore, Depends(status_update)],
    deps: Annotated[PipelineDeps, Depends(get_pipeline_deps)],
) -> JobAccepted:
    """Queue processing of one attempt; poll the job for the result path."""
    _check_container(request.storage, deps.config)

    async def work(progress: Any) -> dict[str, Any]:
        return await run_attempt(request, deps, progress)

    return await _queue(ATTEMPT_JOB_TASK_TYPE, request.attempt_id, status_store, background_tasks, work)


@router.post("/clips", response_model=JobAccepted, response_model_by_alias=True, status_code=status.HTTP_202_ACCEPTED, summary="Cut evidence clips to keep")
async def api_start_clip_job(
    request: ClipJobRequest,
    background_tasks: BackgroundTasks,
    status_store: Annotated[StatusStore, Depends(status_update)],
    deps: Annotated[PipelineDeps, Depends(get_pipeline_deps)],
) -> JobAccepted:
    """Queue cutting the cited intervals into clips, so the full recording can be deleted."""
    _check_container(request.storage, deps.config)

    async def work(progress: Any) -> dict[str, Any]:
        return await run_clips(request, deps, progress)

    return await _queue(CLIP_JOB_TASK_TYPE, request.attempt_id, status_store, background_tasks, work)


async def _known_job(job_id: str, status_store: StatusStore) -> dict[str, Any]:
    job = await status_store.get_async(job_id)
    if not job or job.get("task_type") not in _TASK_TYPES:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Clinical-skills job '{job_id}' not found.")
    return job


@router.get("/jobs/{job_id}", response_model=JobStatusResponse, response_model_by_alias=True, summary="Get a clinical-skills job's status")
async def api_get_job(
    job_id: str,
    status_store: Annotated[StatusStore, Depends(status_update)],
) -> JobStatusResponse:
    """Status from the shared status row; ``resultPath`` is set once the job has completed."""
    job = await _known_job(job_id, status_store)
    job_status, error = effective_job_status(job)
    completed = job_status == "completed"
    return JobStatusResponse(
        job_id=job_id,
        attempt_id=job.get("attempt_id"),
        status=job_status if job_status in {"started", "in_progress", "completed", "failed", "cancelled"} else "failed",  # type: ignore[arg-type]
        stage=detail_text(job.get("detail")),
        created_at=str(job["created_at"]) if job.get("created_at") else None,
        updated_at=str(job["updated_at"]) if job.get("updated_at") else None,
        end_time=job.get("end_time"),
        error=error,
        error_code=_error_code(job, job_status, error),
        result_path=job.get("result_path") if completed else None,
        recording_path=job.get("recording_path") if completed else None,
        outcome=job.get("outcome") if completed else None,
    )


@router.post("/jobs/{job_id}/cancel", response_model=JobCancelResponse, response_model_by_alias=True, summary="Cancel a clinical-skills job")
async def api_cancel_job(
    job_id: str,
    status_store: Annotated[StatusStore, Depends(status_update)],
) -> JobCancelResponse:
    """Stop a running job; a finished job is left as it is."""
    job = await _known_job(job_id, status_store)
    job_status, _ = effective_job_status(job)
    if job_status in TERMINAL_JOB_STATUSES:
        return JobCancelResponse(job_id=job_id, status=job_status, message=f"Job already {job_status}; nothing to cancel.")
    stopped_here = await cancel_job(job_id, status_store)
    return JobCancelResponse(job_id=job_id, status="cancelled", message="Job stopped." if stopped_here else "Cancellation recorded; the job stops within a few seconds.")


@router.post("/rubrics/validate", response_model=RubricValidationResponse, response_model_by_alias=True, summary="Validate a rubric")
async def api_validate_rubric(rubric: Annotated[dict[str, Any], Body(...)]) -> RubricValidationResponse:
    """Check a rubric document; returns its reference and content hash when valid."""
    try:
        parsed = Rubric.model_validate(rubric)
    except ValidationError as error:
        problems = [f"{'.'.join(str(part) for part in item['loc']) or 'rubric'}: {item['msg']}" for item in error.errors()]
        return RubricValidationResponse(valid=False, errors=problems)
    return RubricValidationResponse(valid=True, reference=parsed.reference, content_hash=parsed.content_hash())


@router.post(
    "/rubrics/from-checklist",
    response_model=ChecklistRubricResponse,
    response_model_by_alias=True,
    summary="Turn a checklist file into rubrics",
)
async def api_rubric_from_checklist(
    request: ChecklistRubricRequest,
    language: Annotated[LanguageModel, Depends(get_language_model)],
) -> ChecklistRubricResponse:
    """Read a PDF, Word, Excel, text or photo checklist with the language model and return one validated rubric per checklist.

    Optional context files (PDF, Word, Excel or text) help the model understand the checklist; items never come from
    them. 422 means the checklist itself cannot be used (the detail says why, for the uploader); 502 means the model failed.
    """
    data = _decode(request.content_base64, "contentBase64")
    if len(data) > MAX_CHECKLIST_BYTES:
        raise HTTPException(status_code=413, detail=f"The checklist file is larger than {MAX_CHECKLIST_BYTES // (1024 * 1024)} MB.")
    context_files = [(item.file_name, _decode(item.content_base64, "contextFiles.contentBase64")) for item in request.context_files]
    for name, content in context_files:
        if len(content) > MAX_CONTEXT_BYTES:
            raise HTTPException(status_code=413, detail=f"The context file {name} is larger than {MAX_CONTEXT_BYTES // (1024 * 1024)} MB.")
    try:
        source = read_checklist_file(request.file_name, data)
        context, notes = read_context_files(context_files)
        drafts = await read_checklists(language, source, context, log_model_usage)
        built, left_out = build_rubrics(drafts, request.skill_key)
    except ChecklistError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ModelCallError as error:
        logger.warning(f"[clinical-skills] Checklist reading failed for {request.skill_key}: {error}")
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="The AI could not read the checklist just now. Try again shortly.") from error
    logger.info(
        f"[clinical-skills] Read checklist {request.skill_key} with {len(context)} context file(s): "
        + "; ".join(f"{rubric.skill_key} {len(rubric.steps)} steps, {len(rubric.criteria)} items" for rubric, _ in built)
    )
    return ChecklistRubricResponse(
        checklists=[
            ChecklistRubric(rubric=rubric.model_dump(mode="json", by_alias=True), reference=rubric.reference, content_hash=rubric.content_hash(), warnings=warnings) for rubric, warnings in built
        ],
        warnings=[*notes, *left_out],
        model=language.name,
    )


def _decode(value: str, field: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"{field} is not valid base64.") from error


@router.post(
    "/feedback/draft",
    response_model=FeedbackDraftResponse,
    response_model_by_alias=True,
    summary="Draft feedback on a reviewed attempt for faculty to edit",
)
async def api_draft_feedback(
    request: FeedbackDraftRequest,
    language: Annotated[LanguageModel | None, Depends(get_feedback_language_model)],
) -> FeedbackDraftResponse:
    """A tip for each item the student missed or that could not be checked, critical first, and a short summary.

    Faculty's outcomes replace the AI's. Faculty edit the draft before the student reads it, so when the language model
    cannot be used or fails, the rubric's own lines are returned instead (``generatedBy: rules``) rather than an error.
    422 means the rubric is not valid.
    """
    try:
        rubric = Rubric.model_validate(request.rubric)
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=_rubric_problems(error)) from error
    draft = await draft_feedback(language, rubric, request.findings or [], request.outcomes or {}, request.context, log_model_usage)
    logger.info(f"[clinical-skills] Drafted feedback on {rubric.reference}: {len(draft.tips)} tip(s), written by the {draft.generated_by}")
    return FeedbackDraftResponse(
        summary=draft.summary,
        items=[FeedbackDraftItem(criterion_key=tip.criterion_key, text=tip.text) for tip in draft.tips],
        generated_by=draft.generated_by,
        model=draft.model,
        prompt_version=draft.prompt_version,
    )


@router.post(
    "/competencies/check",
    response_model=CompetencyCheckResponse,
    response_model_by_alias=True,
    summary="Check that competency codes describe the skills they are mapped to",
)
async def api_check_competencies(
    request: CompetencyCheckRequest,
    language: Annotated[LanguageModel | None, Depends(get_feedback_language_model)],
) -> CompetencyCheckResponse:
    """For each skill mapped to a code: matches, different, unsure, or unchecked when no model could check it.

    Codes are compared with their own text in the curriculum version given, because curricula renumber their
    competencies. Faculty confirm every mapping; a model outage leaves mappings unchecked instead of failing.
    """
    items = [CompetencyItem(item.key, item.skill, item.code, item.description, item.curriculum) for item in request.items]
    verdicts, model = await check_competencies(language, items, log_model_usage)
    logger.info(f"[clinical-skills] Checked {len(items)} competency mapping(s): " + ", ".join(f"{v.key} {v.verdict}" for v in verdicts[:10]))
    return CompetencyCheckResponse(
        results=[CompetencyCheckResult(key=v.key, verdict=v.verdict, reason=v.reason) for v in verdicts],  # type: ignore[arg-type]
        model=model,
        prompt_version=COMPETENCY_CHECK_VERSION,
    )


def _rubric_problems(error: ValidationError) -> str:
    """A plain message saying why a rubric is not valid."""
    problems = "; ".join(f"{'.'.join(str(part) for part in item['loc']) or 'rubric'}: {item['msg'].removeprefix('Value error, ')}" for item in error.errors()[:3])
    return f"The rubric is not valid: {problems}" + ("" if problems.endswith(".") else ".")


@router.get("/rubric-templates", summary="List bundled draft rubrics")
async def api_list_rubric_templates() -> list[dict[str, Any]]:
    """Draft rubrics shipped with the service, as starting points for faculty."""
    templates = []
    for path in sorted(RUBRICS_DIR.glob("*.json")):
        rubric = load_bundled_rubric(path.stem)
        templates.append({"name": path.stem, "skillKey": rubric.skill_key, "title": rubric.title, "version": rubric.version})
    return templates


@router.get("/rubric-templates/{name}", summary="Get a bundled draft rubric")
async def api_get_rubric_template(name: str) -> dict[str, Any]:
    """One bundled rubric as camelCase JSON."""
    if not _TEMPLATE_NAME.match(name):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown template.")
    try:
        rubric = load_bundled_rubric(name)
    except FileNotFoundError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    return rubric.model_dump(mode="json", by_alias=True)
