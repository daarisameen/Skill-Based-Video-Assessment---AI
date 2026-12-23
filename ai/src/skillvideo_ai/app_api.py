"""The app API the web app and scripts use: skills, runs, media and the health check.

There is no login: the service listens on 127.0.0.1 by default.

- ``GET  /health``                         service and AI readiness
- ``GET  /api/templates``                  bundled rubrics
- ``GET  /api/skills``                     skills (without rubrics), newest first
- ``GET  /api/skills/{key}``               one skill with its rubric
- ``DELETE /api/skills/{key}``             delete a skill (runs keep their own copy of the rubric)
- ``POST /api/skills/from-checklist``      multipart ``file`` + ``context`` (0..5): read a checklist into skills
- ``POST /api/skills/from-template``       ``{name}``: the skill of a bundled rubric
- ``POST /api/runs``                       multipart ``skillKey`` + ``video``: check a video (202, processed in the background;
                                            503 when the AI is not set up)
- ``GET  /api/runs``                       runs (without results and rubrics), newest first
- ``GET  /api/runs/{id}``                  one run with its result and rubric
- ``DELETE /api/runs/{id}``                delete a run and its files
- ``POST /api/runs/{id}/retry``            process a failed, cancelled or quality-failed run again (202)
- ``POST /api/runs/{id}/cancel``           stop a queued or processing run
- ``POST /api/runs/{id}/feedback-draft``   draft feedback on a completed run
- ``GET  /media/{path}``                   files in the media folder, with HTTP Range support
"""

from __future__ import annotations

import asyncio
import mimetypes
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Body, Depends, File, Form, HTTPException, Response, UploadFile, status
from fastapi.responses import FileResponse

from skillvideo_ai.adapters import LanguageModel, build_checklist_language, build_vision
from skillvideo_ai.api import get_clinical_skills_config, get_feedback_language_model
from skillvideo_ai.checklist import MAX_CHECKLIST_BYTES, MAX_CONTEXT_BYTES, MAX_CONTEXT_FILES
from skillvideo_ai.config import ClinicalSkillsConfig
from skillvideo_ai.media import media_tools_available
from skillvideo_ai.pipeline import PipelineDeps, build_deps
from skillvideo_ai.settings import REPO_DIR, get_settings
from skillvideo_ai.storage import UnsafePathError
from skillvideo_ai.workspace import Workspace, WorkspaceError, bundled_templates

CONTENT_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".json": "application/json",
    ".csv": "text/csv; charset=utf-8",
    ".vtt": "text/vtt; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".wav": "audio/wav",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}
_RUN_LIST_EXCLUDE = {"result", "rubric"}

router = APIRouter(prefix="/api", tags=["App"])
health_router = APIRouter(tags=["Health"])
media_router = APIRouter(tags=["Media"])


# --- Dependencies (overridden in tests) ---------------------------------------------------------------------


def get_workspace() -> Workspace:
    """The workspace of this service's settings."""
    return Workspace.from_settings(get_settings())


def get_run_deps(
    config: Annotated[ClinicalSkillsConfig, Depends(get_clinical_skills_config)],
    workspace: Annotated[Workspace, Depends(get_workspace)],
) -> PipelineDeps:
    """Pipeline dependencies that read and write the workspace's media folder."""
    return build_deps(config, workspace.store)


def get_checklist_language(config: Annotated[ClinicalSkillsConfig, Depends(get_clinical_skills_config)]) -> tuple[LanguageModel | None, str | None]:
    """The language model that reads checklists, or None with the reason (asked for only when a file is new)."""
    return build_checklist_language(config)


WorkspaceDep = Annotated[Workspace, Depends(get_workspace)]


def _http(error: WorkspaceError) -> HTTPException:
    return HTTPException(status_code=error.status, detail=error.message)


# --- Health ----------------------------------------------------------------------------------------------------


def ai_readiness(config: ClinicalSkillsConfig) -> dict[str, Any]:
    """Whether a video can be checked: a usable vision model and the media tools; ``reason`` says what to set when not."""
    vision, why = build_vision(config)
    reason: str | None = None
    if vision is None:
        hint = (
            f"Add GOOGLE_API_KEY=<your Gemini API key> to {REPO_DIR / '.env'} (no restart needed)."
            if "GOOGLE_API_KEY" in (why or "") or config.vision.provider in {"google", "vertex"}
            else "Set CLINICAL_SKILLS_VISION_MODEL in .env (no restart needed)."
        )
        reason = f"{why or 'No vision model is configured.'} {hint}"
    elif not media_tools_available():
        reason = "ffmpeg and ffprobe are not installed: install ffmpeg (for example `brew install ffmpeg`)."
    return {"vision": str(config.vision), "speech": str(config.speech), "ready": reason is None, "reason": reason}


def require_ai_ready(config: Annotated[ClinicalSkillsConfig, Depends(get_clinical_skills_config)]) -> None:
    """503 with the same reason as ``/health`` when a video cannot be checked (overridden in tests)."""
    readiness = ai_readiness(config)
    if not readiness["ready"]:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=readiness["reason"])


@health_router.get("/health", summary="Service and AI readiness")
async def health(config: Annotated[ClinicalSkillsConfig, Depends(get_clinical_skills_config)]) -> dict[str, Any]:
    """``{status: "ok", ai: {vision, speech, ready, reason}}``."""
    return {"status": "ok", "ai": ai_readiness(config)}


# --- Templates and skills ---------------------------------------------------------------------------------


@router.get("/templates", summary="Bundled rubrics")
async def list_templates() -> list[dict[str, Any]]:
    """``[{name, skillKey, title, version}]``."""
    return bundled_templates()


@router.get("/skills", summary="Skills, newest first")
async def list_skills(workspace: WorkspaceDep) -> list[dict[str, Any]]:
    """Every skill without its rubric."""
    return [skill.to_json(exclude={"rubric"}) for skill in workspace.list_skills()]


@router.get("/skills/{key}", summary="One skill")
async def get_skill(key: str, workspace: WorkspaceDep) -> dict[str, Any]:
    """The skill with its rubric."""
    try:
        return workspace.require_skill(key).to_json()
    except WorkspaceError as error:
        raise _http(error) from error


@router.delete("/skills/{key}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a skill")
async def delete_skill(key: str, workspace: WorkspaceDep) -> Response:
    """Runs made with the skill keep their own copy of its rubric."""
    try:
        workspace.delete_skill(key)
    except WorkspaceError as error:
        raise _http(error) from error
    return Response(status_code=status.HTTP_204_NO_CONTENT)


async def _read_upload(upload: UploadFile, limit: int, what: str) -> bytes:
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"The {what} is larger than {limit // (1024 * 1024)} MB.")
    return data


@router.post("/skills/from-checklist", summary="Read a checklist file into skills")
async def skills_from_checklist(
    workspace: WorkspaceDep,
    language: Annotated[tuple[LanguageModel | None, str | None], Depends(get_checklist_language)],
    file: Annotated[UploadFile, File(description="The checklist: PDF, Word (.docx), Excel (.xlsx), text, CSV or a photo (PNG, JPEG)")],
    context: Annotated[list[UploadFile] | None, File(description="Up to 5 context files (PDF, Word, Excel, text)")] = None,
) -> dict[str, Any]:
    """``{skills, warnings, reused}``: one skill per checklist in the file, in the file's order, each with its rubric.

    The same file (with the same context files) again gives back the same skills without a model call (``reused``).
    503 when no language model is set up; 413/415/422 with a readable ``detail`` for files that cannot be used.
    """
    context = context or []
    if len(context) > MAX_CONTEXT_FILES:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Add at most {MAX_CONTEXT_FILES} context files.")
    content = await _read_upload(file, MAX_CHECKLIST_BYTES, "checklist file")
    context_files = [(item.filename or f"context-{index}", await _read_upload(item, MAX_CONTEXT_BYTES, f"context file {item.filename or index}")) for index, item in enumerate(context, start=1)]
    model, reason = language
    try:
        read = await workspace.skills_from_checklist(file.filename or "checklist", content, context_files, model, reason)
    except WorkspaceError as error:
        raise _http(error) from error
    return read.to_json()


@router.post("/skills/from-template", summary="The skill of a bundled rubric")
async def skill_from_template(workspace: WorkspaceDep, name: Annotated[str, Body(embed=True, max_length=100)]) -> dict[str, Any]:
    """Made the first time, then reused."""
    try:
        return workspace.skill_from_template(name).to_json()
    except WorkspaceError as error:
        raise _http(error) from error


# --- Runs ------------------------------------------------------------------------------------------------------


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED, summary="Check a video against a skill", dependencies=[Depends(require_ai_ready)])
async def create_run(
    workspace: WorkspaceDep,
    deps: Annotated[PipelineDeps, Depends(get_run_deps)],
    background_tasks: BackgroundTasks,
    skill_key: Annotated[str, Form(alias="skillKey", max_length=64)],
    video: Annotated[UploadFile, File(description="MP4, MOV or WebM, at most 380 MB")],
) -> dict[str, Any]:
    """Stores the video and queues the run; poll ``GET /api/runs/{id}`` for its stage and result.

    503 with the reason when the AI is not set up (the same reason ``/health`` gives); 404/413/415 for the skill or video.
    """
    try:
        skill = workspace.require_skill(skill_key)
        run = await asyncio.to_thread(workspace.create_run, skill, video.filename or "video.mp4", video.file)
    except WorkspaceError as error:
        raise _http(error) from error
    background_tasks.add_task(workspace.process, run.id, deps)
    return run.to_json()


@router.get("/runs", summary="Runs, newest first")
async def list_runs(workspace: WorkspaceDep) -> list[dict[str, Any]]:
    """Every run without its result and rubric."""
    return [run.to_json(exclude=_RUN_LIST_EXCLUDE) for run in workspace.list_runs()]


@router.get("/runs/{run_id}", summary="One run")
async def get_run(run_id: str, workspace: WorkspaceDep) -> dict[str, Any]:
    """The run with its result (once completed) and rubric."""
    try:
        return workspace.require_run(run_id).to_json()
    except WorkspaceError as error:
        raise _http(error) from error


@router.delete("/runs/{run_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a run")
async def delete_run(run_id: str, workspace: WorkspaceDep) -> Response:
    """Stops it when it is running, then deletes it and its files."""
    try:
        await workspace.delete_run(run_id)
    except WorkspaceError as error:
        raise _http(error) from error
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/runs/{run_id}/retry", status_code=status.HTTP_202_ACCEPTED, summary="Process a run again", dependencies=[Depends(require_ai_ready)])
async def retry_run(
    run_id: str,
    workspace: WorkspaceDep,
    deps: Annotated[PipelineDeps, Depends(get_run_deps)],
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    """For a failed (including interrupted), cancelled or quality-failed run, with the same video."""
    try:
        run = workspace.prepare_retry(run_id)
    except WorkspaceError as error:
        raise _http(error) from error
    background_tasks.add_task(workspace.process, run.id, deps)
    return run.to_json()


@router.post("/runs/{run_id}/cancel", summary="Stop a run")
async def cancel_run(run_id: str, workspace: WorkspaceDep) -> dict[str, Any]:
    """A finished run is left as it is."""
    try:
        return (await workspace.cancel(run_id)).to_json()
    except WorkspaceError as error:
        raise _http(error) from error


@router.post("/runs/{run_id}/feedback-draft", summary="Draft feedback on a completed run")
async def feedback_draft(
    run_id: str,
    workspace: WorkspaceDep,
    language: Annotated[LanguageModel | None, Depends(get_feedback_language_model)],
) -> dict[str, Any]:
    """``{summary, items: [{criterionKey, text}], generatedBy, model, promptVersion}``; the rules write it without a model."""
    try:
        draft = await workspace.feedback_draft(run_id, language)
    except WorkspaceError as error:
        raise _http(error) from error
    return draft.model_dump(mode="json", by_alias=True)


# --- Media -----------------------------------------------------------------------------------------------------


def content_type(name: str) -> str:
    """The content type for a media file name."""
    suffix = name[name.rfind(".") :].lower() if "." in name else ""
    return CONTENT_TYPES.get(suffix) or mimetypes.guess_type(name)[0] or "application/octet-stream"


@media_router.api_route("/media/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
async def media(path: str, workspace: WorkspaceDep) -> FileResponse:
    """A file in the media folder (only the clinical-skills container); supports ``Range`` for video seeking."""
    container, _, rest = path.partition("/")
    if container != workspace.container or not rest:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    try:
        file = workspace.store.resolve(container, rest)
    except UnsafePathError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.") from error
    if not file.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    return FileResponse(file, media_type=content_type(file.name), headers={"Cache-Control": "no-cache"})
