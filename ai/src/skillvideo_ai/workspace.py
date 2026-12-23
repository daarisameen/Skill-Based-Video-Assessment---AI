"""The app layer: skills and runs kept as JSON files, doing what the original system's API did for its checklist flow.

Pilot flow: upload a checklist, the AI reads it into a rubric (a file may hold several checklists: pick one), upload a
video of the skill, the AI checks the video against the rubric, read the results.

- A **skill** is a rubric and where it came from: read from an uploaded checklist file, or copied from a bundled
  template. Kept at ``<DATA_DIR>/skills/<key>.json``. Checklist skills are keyed by their files' content, so the same
  files give the same skills without reading them again.
- A **run** is one video checked against one skill, kept at ``<DATA_DIR>/runs/<id>.json`` with its media under
  ``<MEDIA_ROOT>/<container>/runs/<id>/``: ``upload/original.<ext>`` (the video as uploaded, kept) and, written by the
  job, ``processed/recording.mp4`` (H.264/AAC) and ``processed/result.json`` (the analysis).

A run is processed by the same job as the raw pipeline API (``run_tracked_job`` around ``run_attempt``), with the
request the original system sent for a learner's practice upload whose AI feedback goes straight to the learner; see
:func:`job_request`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.alias_generators import to_camel

from skillvideo_ai.adapters import ModelCallError
from skillvideo_ai.checklist import (
    MAX_CHECKLIST_BYTES,
    MAX_CHECKLISTS_PER_FILE,
    MAX_CONTEXT_BYTES,
    MAX_CONTEXT_FILES,
    ChecklistError,
    build_rubrics,
    read_checklist_file,
    read_checklists,
    read_context_files,
)
from skillvideo_ai.feedback_draft import draft_feedback
from skillvideo_ai.media import MediaToolMissingError
from skillvideo_ai.models import (
    ATTEMPT_JOB_TASK_TYPE,
    Analysis,
    AttemptJobRequest,
    FeedbackDraftItem,
    FeedbackDraftResponse,
    FeedbackFinding,
    Lane,
    StorageRef,
)
from skillvideo_ai.pipeline import OUTCOME_QUALITY_FAILED, WAITING_FOR_WORKER, ModelUnavailableError, log_model_usage, run_attempt
from skillvideo_ai.privacy import Subject
from skillvideo_ai.rubric import RUBRICS_DIR, Rubric, load_bundled_rubric
from skillvideo_ai.status import StatusStore, active_tasks, cancel_job, run_tracked_job
from skillvideo_ai.storage import LocalFolderStore

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Sequence

    from skillvideo_ai.adapters import LanguageModel
    from skillvideo_ai.pipeline import PipelineDeps
    from skillvideo_ai.settings import Settings

# Raised when the AI reads checklists differently enough that files read before should be read again. Part of every
# checklist skill's key, as in the original system (where it was 4 when this service was split out).
CHECKLIST_READER = 4
MAX_VIDEO_BYTES = 380 * 1024 * 1024
VIDEO_SUFFIXES = (".mp4", ".mov", ".webm")
ACTIVE_RUN_STATUSES = ("queued", "processing")
RETRY_STATUSES = ("failed", "quality_failed", "cancelled")
ERROR_INTERRUPTED = "interrupted"
ERROR_MODEL_UNAVAILABLE = "model_unavailable"
ERROR_FAILED = "failed"
ERROR_QUALITY = "quality_failed"

MAX_KEY_LENGTH = 64
MAX_FILE_NAME_LENGTH = 255
SKILL_KEY = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")
RUN_ID = re.compile(r"^[0-9a-f]{32}$")
TEMPLATE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*(?:\.v[0-9]+)?$")
_COPY_CHUNK = 1024 * 1024
# What a video file starts with: an ISO base media box (mp4, mov) or an EBML header (webm).
_ISO_BOXES = (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot")
_EBML = b"\x1a\x45\xdf\xa3"
_ISO_BOX_END = 8  # an ISO box: 4 bytes of size, then 4 bytes of type


# --- Errors the API turns into status codes ------------------------------------------------------------------


class WorkspaceError(Exception):
    """A request that cannot be done; ``status`` is the HTTP status the API answers with."""

    status = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(WorkspaceError):
    status = 404


class ConflictError(WorkspaceError):
    status = 409


class TooLargeError(WorkspaceError):
    status = 413


class UnsupportedFileError(WorkspaceError):
    status = 415


class UnreadableChecklistError(WorkspaceError):
    status = 422


class NoModelError(WorkspaceError):
    status = 503


class ModelFailedError(WorkspaceError):
    status = 502


# --- Stored documents ----------------------------------------------------------------------------------------


class AppModel(BaseModel):
    """JSON with camelCase names; unknown fields in stored files are ignored."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")

    def to_json(self, *, exclude: set[str] | None = None) -> dict[str, Any]:
        """JSON with camelCase names, without the named fields (given by their snake_case names)."""
        return self.model_dump(mode="json", by_alias=True, exclude=exclude)


class Skill(AppModel):
    key: str
    title: str
    source: Literal["checklist", "template"]
    source_file_name: str | None = None
    context_file_names: list[str] = Field(default_factory=list)
    created_at: str
    item_count: int
    # Notes from reading the checklist for this skill, such as items no video can show.
    warnings: list[str] = Field(default_factory=list)
    rubric: dict[str, Any]


class RunError(AppModel):
    code: str
    message: str


class Run(AppModel):
    id: str
    skill_key: str
    skill_title: str
    status: Literal["queued", "processing", "completed", "quality_failed", "failed", "cancelled"]
    stage: str | None = None
    created_at: str
    updated_at: str
    video_file_name: str
    video_url: str
    error: RunError | None = None
    result: dict[str, Any] | None = None
    rubric: dict[str, Any]
    # Bookkeeping
    job_id: str | None = None
    upload_path: str
    recording_path: str | None = None
    result_path: str | None = None
    outcome: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    worker_pid: int | None = None
    tries: int = 0


@dataclass
class ChecklistSkills:
    """The skills of one checklist upload, in the file's order."""

    skills: list[Skill]
    warnings: list[str] = dataclass_field(default_factory=list)
    reused: bool = False

    def to_json(self) -> dict[str, Any]:
        """``{skills, warnings, reused}`` with each skill's rubric."""
        return {"skills": [skill.to_json() for skill in self.skills], "warnings": list(self.warnings), "reused": self.reused}


# --- Helpers ---------------------------------------------------------------------------------------------------


def now_iso() -> str:
    """Current UTC time as ISO-8601 with a zone."""
    return datetime.now(UTC).isoformat()


def checklist_key(content: bytes, context: Iterable[bytes] = ()) -> str:
    """``checklist-`` and the start of a SHA-256 of the reader version and the files.

    The same checklist file with the same context files (in any order) always gives the same key, until
    :data:`CHECKLIST_READER` changes. Same computation as the original system's API.
    """
    parts = [f"reader-{CHECKLIST_READER}", hashlib.sha256(content).hexdigest().upper()]
    parts.extend(sorted(hashlib.sha256(item).hexdigest().upper() for item in context))
    return "checklist-" + hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _checklist_part(skill_key: str, key: str) -> int | None:
    """0 for the key of a file with one checklist, n for ``key-n`` of a file with several; None for any other key."""
    if skill_key == key:
        return 0
    rest = skill_key.removeprefix(key + "-")
    return int(rest) if rest != skill_key and rest.isdigit() and int(rest) > 0 else None


def _checklist_keys_fit(keys: Sequence[str], key: str) -> bool:
    if not 0 < len(keys) <= MAX_CHECKLISTS_PER_FILE or len(set(keys)) != len(keys):
        return False
    if len(keys) == 1:
        return _checklist_part(keys[0], key) is not None
    return all((_checklist_part(k, key) or 0) > 0 for k in keys)


def upload_name(file_name: str | None, fallback: str) -> str:
    """The file's own name without folders, at most 255 characters."""
    name = PurePath((file_name or "").replace("\\", "/")).name.strip()
    if not name:
        return fallback
    return name if len(name) <= MAX_FILE_NAME_LENGTH else name[: MAX_FILE_NAME_LENGTH - 1] + "…"


def user_error(error: BaseException) -> str:
    """A job's error as text: the reason first, for the run's message."""
    if isinstance(error, MediaToolMissingError):
        return "ffmpeg and ffprobe are not installed on this machine, so the video cannot be processed."
    return f"{type(error).__name__}: {error}"[:500]


def looks_like_video(head: bytes, suffix: str) -> bool:
    """Whether the first bytes fit the file type: an ISO media box for mp4/mov, an EBML header for webm."""
    if suffix == ".webm":
        return head.startswith(_EBML)
    return len(head) >= _ISO_BOX_END and head[4:_ISO_BOX_END] in _ISO_BOXES


def _process_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Write through a temporary file, so a reader never sees half a document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        logger.warning(f"[workspace] Skipping {path.name}: {error}")
        return None
    return data if isinstance(data, dict) else None


def bundled_templates() -> list[dict[str, Any]]:
    """The draft rubrics shipped with the service: ``[{name, skillKey, title, version}]``."""
    templates = []
    for path in sorted(RUBRICS_DIR.glob("*.json")):
        rubric = load_bundled_rubric(path.stem)
        templates.append({"name": path.stem, "skillKey": rubric.skill_key, "title": rubric.title, "version": rubric.version})
    return templates


# --- The workspace ---------------------------------------------------------------------------------------------


class Workspace:
    """Skills and runs under one data folder, and the media folder the jobs use."""

    def __init__(
        self,
        data_dir: Path,
        media_root: Path,
        container: str,
        *,
        attempt_runner: Callable[..., Awaitable[dict[str, Any]]] | None = None,
        status_store: StatusStore | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.skills_dir = self.data_dir / "skills"
        self.runs_dir = self.data_dir / "runs"
        self.store = LocalFolderStore(media_root)
        self.container = container
        self._attempt_runner = attempt_runner or run_attempt
        self.status = status_store or StatusStore()

    @classmethod
    def from_settings(cls, settings: Settings, **kwargs: Any) -> Workspace:
        """The workspace the settings describe."""
        return cls(settings.DATA_DIR, settings.media_root, settings.CLINICAL_SKILLS_CONTAINER, **kwargs)

    # --- Skills ----------------------------------------------------------------------------------------------

    def _skill_file(self, key: str) -> Path:
        if not SKILL_KEY.match(key) or len(key) > MAX_KEY_LENGTH:
            msg = f"'{key}' is not a skill key."
            raise NotFoundError(msg)
        return self.skills_dir / f"{key}.json"

    def list_skills(self) -> list[Skill]:
        """Every skill, newest first."""
        skills = []
        for path in self.skills_dir.glob("*.json") if self.skills_dir.is_dir() else []:
            data = _read_json(path)
            if data is None:
                continue
            try:
                skills.append(Skill.model_validate(data))
            except ValidationError as error:
                logger.warning(f"[workspace] Skipping skill file {path.name}: {error.error_count()} problem(s)")
        return sorted(skills, key=lambda skill: (skill.created_at, skill.key), reverse=True)

    def get_skill(self, key: str) -> Skill | None:
        """One skill, or None."""
        try:
            data = _read_json(self._skill_file(key))
        except NotFoundError:
            return None
        return Skill.model_validate(data) if data is not None else None

    def require_skill(self, key: str) -> Skill:
        """One skill; :class:`NotFoundError` when there is none."""
        skill = self.get_skill(key)
        if skill is None:
            msg = f"There is no skill '{key}'."
            raise NotFoundError(msg)
        return skill

    def save_skill(self, skill: Skill) -> Skill:
        """Store a skill, replacing one with the same key."""
        _write_json(self._skill_file(skill.key), skill.to_json())
        return skill

    def delete_skill(self, key: str) -> None:
        """Delete a skill; its runs keep their own copy of the rubric."""
        path = self._skill_file(key)
        if not path.is_file():
            msg = f"There is no skill '{key}'."
            raise NotFoundError(msg)
        path.unlink()

    def _checklist_skills(self, key: str) -> list[Skill]:
        """The skills of one checklist upload, in the file's order: ``key``, or ``key-1``, ``key-2``..."""
        found = [(part, skill) for skill in self.list_skills() if skill.source == "checklist" and (part := _checklist_part(skill.key, key)) is not None]
        several = [(part, skill) for part, skill in found if part > 0]
        chosen = several or found
        return [skill for _, skill in sorted(chosen, key=lambda item: item[0])]

    async def skills_from_checklist(
        self,
        file_name: str,
        content: bytes,
        context_files: Sequence[tuple[str, bytes]],
        language: LanguageModel | None,
        language_unavailable: str | None = None,
    ) -> ChecklistSkills:
        """Skills from a checklist file: the language model reads each checklist in it into a rubric.

        Optional context files (a session plan, a list of skills) help it understand the checklist; items never come
        from them. The same files again give back the skills already read, without a model call.
        """
        name = upload_name(file_name, "checklist")
        if not content:
            msg = "The checklist file is empty."
            raise UnreadableChecklistError(msg)
        if len(content) > MAX_CHECKLIST_BYTES:
            msg = f"The checklist file is larger than {MAX_CHECKLIST_BYTES // (1024 * 1024)} MB."
            raise TooLargeError(msg)
        if len(context_files) > MAX_CONTEXT_FILES:
            msg = f"Add at most {MAX_CONTEXT_FILES} context files."
            raise WorkspaceError(msg)
        context = [(upload_name(file, f"context-{index}"), data) for index, (file, data) in enumerate(context_files, start=1)]
        for file, data in context:
            if not data:
                msg = f"The context file {file} is empty."
                raise UnreadableChecklistError(msg)
            if len(data) > MAX_CONTEXT_BYTES:
                msg = f"The context file {file} is larger than {MAX_CONTEXT_BYTES // (1024 * 1024)} MB."
                raise TooLargeError(msg)

        key = checklist_key(content, (data for _, data in context))
        existing = self._checklist_skills(key)
        if existing:
            return ChecklistSkills(skills=existing, reused=True)
        if language is None:
            msg = f"No language model is available to read checklists: {language_unavailable or 'none is configured'}"
            raise NoModelError(msg)

        try:
            source = read_checklist_file(name, content)
            context_sources, notes = read_context_files(context)
            drafts = await read_checklists(language, source, context_sources, log_model_usage)
            built, left_out = build_rubrics(drafts, key)
        except ChecklistError as error:
            raise UnreadableChecklistError(str(error)) from error
        except ModelCallError as error:
            logger.warning(f"[workspace] Reading checklist {name} failed: {error}")
            msg = "The AI could not read the checklist just now. Try again shortly."
            raise ModelFailedError(msg) from error
        if not _checklist_keys_fit([rubric.skill_key for rubric, _ in built], key):
            msg = "The AI returned rubrics that do not match this checklist."
            raise ModelFailedError(msg)

        created = now_iso()
        skills = [
            self.save_skill(
                Skill(
                    key=rubric.skill_key,
                    title=rubric.title,
                    source="checklist",
                    source_file_name=name,
                    context_file_names=[file for file, _ in context],
                    created_at=created,
                    item_count=len(rubric.criteria),
                    warnings=list(warnings),
                    rubric=rubric.model_dump(mode="json", by_alias=True),
                )
            )
            for rubric, warnings in built
        ]
        logger.info(f"[workspace] Read checklist {name}: " + "; ".join(f"{s.key} '{s.title}' {s.item_count} items" for s in skills))
        return ChecklistSkills(skills=skills, warnings=[*notes, *left_out], reused=False)

    def skill_from_template(self, name: str) -> Skill:
        """The skill of a bundled template (made the first time, then reused)."""
        if not TEMPLATE_NAME.match(name):
            msg = f"There is no template '{name}'."
            raise NotFoundError(msg)
        try:
            rubric = load_bundled_rubric(name)
        except FileNotFoundError as error:
            msg = f"There is no template '{name}'."
            raise NotFoundError(msg) from error
        existing = self.get_skill(rubric.skill_key)
        if existing is not None:
            return existing
        return self.save_skill(
            Skill(
                key=rubric.skill_key,
                title=rubric.title,
                source="template",
                source_file_name=name,
                created_at=now_iso(),
                item_count=len(rubric.criteria),
                rubric=rubric.model_dump(mode="json", by_alias=True),
            )
        )

    # --- Runs ------------------------------------------------------------------------------------------------

    def _run_file(self, run_id: str) -> Path:
        if not RUN_ID.match(run_id):
            msg = f"There is no run '{run_id}'."
            raise NotFoundError(msg)
        return self.runs_dir / f"{run_id}.json"

    def _run_folder(self, run_id: str) -> str:
        """The run's folder in the container (``run_id`` is checked by every caller first)."""
        return f"runs/{run_id}"

    def _run_dir(self, run_id: str) -> Path:
        """The run's media folder on disk."""
        self._run_file(run_id)  # refuses anything but a run id
        return self.store.root / self.container / self._run_folder(run_id)

    def media_url(self, path: str) -> str:
        """The ``/media/...`` URL of a file in the container."""
        return f"/media/{self.container}/{path}"

    def list_runs(self) -> list[Run]:
        """Every run, newest first."""
        runs = []
        for path in self.runs_dir.glob("*.json") if self.runs_dir.is_dir() else []:
            data = _read_json(path)
            if data is None:
                continue
            try:
                runs.append(self._settle(Run.model_validate(data)))
            except ValidationError as error:
                logger.warning(f"[workspace] Skipping run file {path.name}: {error.error_count()} problem(s)")
        return sorted(runs, key=lambda run: (run.created_at, run.id), reverse=True)

    def _settle(self, run: Run) -> Run:
        """A run left unfinished by another process that has since exited (such as a stopped command line) is failed."""
        if run.status not in ACTIVE_RUN_STATUSES or not run.worker_pid or run.worker_pid == os.getpid() or _process_alive(run.worker_pid):
            return run
        return self._interrupt(run.id, "Processing stopped because the process working on it exited. Retry to process the video again.") or run

    def _interrupt(self, run_id: str, message: str) -> Run | None:
        return self._update(run_id, status="failed", stage="Failed", error=RunError(code=ERROR_INTERRUPTED, message=message), finished_at=now_iso())

    def get_run(self, run_id: str) -> Run | None:
        """One run, or None."""
        try:
            data = _read_json(self._run_file(run_id))
        except NotFoundError:
            return None
        return Run.model_validate(data) if data is not None else None

    def require_run(self, run_id: str) -> Run:
        """One run; :class:`NotFoundError` when there is none."""
        run = self.get_run(run_id)
        if run is None:
            msg = f"There is no run '{run_id}'."
            raise NotFoundError(msg)
        return self._settle(run)

    def save_run(self, run: Run) -> Run:
        """Store a run."""
        _write_json(self._run_file(run.id), run.to_json())
        return run

    def _update(self, run_id: str, **changes: Any) -> Run | None:
        """Change a stored run; None when it has been deleted meanwhile (then nothing is written)."""
        run = self.get_run(run_id)
        if run is None:
            return None
        updated = run.model_copy(update={**changes, "updated_at": now_iso()})
        return self.save_run(updated)

    def create_run(self, skill: Skill, video_file_name: str, video: BinaryIO, *, max_bytes: int = MAX_VIDEO_BYTES) -> Run:
        """Store an uploaded video for ``skill`` as a queued run. The video is copied in chunks with its size checked."""
        name = upload_name(video_file_name, "video.mp4")
        suffix = PurePath(name).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            msg = "Upload the video as MP4, MOV or WebM."
            raise UnsupportedFileError(msg)
        run_id = uuid.uuid4().hex
        upload_path = f"{self._run_folder(run_id)}/upload/original{suffix}"
        target = self.store.resolve(self.container, upload_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        try:
            with target.open("wb") as handle:
                head = video.read(16)
                if not looks_like_video(head, suffix):
                    msg = f"{name} does not look like a {suffix[1:].upper()} video."
                    raise UnsupportedFileError(msg)
                handle.write(head)
                size = len(head)
                while chunk := video.read(_COPY_CHUNK):
                    size += len(chunk)
                    if size > max_bytes:
                        msg = f"The video is larger than {max_bytes // (1024 * 1024)} MB."
                        raise TooLargeError(msg)
                    handle.write(chunk)
        except BaseException:
            shutil.rmtree(self._run_dir(run_id), ignore_errors=True)
            raise
        created = now_iso()
        run = Run(
            id=run_id,
            skill_key=skill.key,
            skill_title=skill.title,
            status="queued",
            stage="Queued",
            created_at=created,
            updated_at=created,
            video_file_name=name,
            video_url=self.media_url(upload_path),
            rubric=skill.rubric,
            job_id=f"job_csk_{run_id}",
            upload_path=upload_path,
            worker_pid=os.getpid(),  # the process that stores the run processes it
        )
        logger.info(f"[workspace] Run {run_id}: {name} ({size / (1024 * 1024):.1f} MB) against {skill.key}")
        return self.save_run(run)

    def job_request(self, run: Run) -> AttemptJobRequest:
        """The job for a run, as the original system sent it for a learner's own practice upload.

        - ``lane=practice``, ``subject=real_student``: a learner practising on their own recording;
        - ``analysis=full``: the AI passes run on every upload;
        - ``failOnModelOutage=true``: the learner sees the AI's answers, so a model outage fails the run (retry later)
          rather than giving answers a model had no part in;
        - ``deleteOriginal=false``: the uploaded video is kept (the original system deleted it itself after success);
        - ``learnerAudioChannel=null``: a phone or laptop recording has no separate microphone channel, so who spoke
          is worked out from what was said;
        - ``attemptCode=null``: there are no printed attempt cards (QR codes) here, so the card check is skipped;
        - no QCPR export.
        """
        return AttemptJobRequest(
            attempt_id=run.id,
            lane=Lane.PRACTICE,
            subject=Subject.REAL_STUDENT,
            analysis=Analysis.FULL,
            storage=StorageRef(container=self.container, recording_path=run.upload_path, output_prefix=f"{self._run_folder(run.id)}/processed/"),
            rubric=Rubric.model_validate(run.rubric),
            attempt_code=None,
            qcpr_path=None,
            learner_audio_channel=None,
            delete_original=False,
            fail_on_model_outage=True,
        )

    async def process(self, run_id: str, deps: PipelineDeps, on_stage: Callable[[str], None] | None = None) -> Run | None:
        """Process a queued run to its end; None when the run was deleted meanwhile.

        Runs one at a time per process (``CLINICAL_SKILLS_MAX_CONCURRENT_JOBS``): a run waiting for its turn stays
        ``queued`` with the stage "Waiting for a free worker".
        """
        run = self.get_run(run_id)
        if run is None or run.status != "queued":
            return run
        try:
            request = self.job_request(run)
        except ValidationError as error:
            problems = "; ".join(f"{'.'.join(str(p) for p in item['loc'])}: {item['msg']}" for item in error.errors()[:3])
            return self._update(run_id, status="failed", stage="Failed", error=RunError(code=ERROR_FAILED, message=f"The skill's rubric is not valid: {problems}"), finished_at=now_iso())
        job_id = run.job_id or f"job_csk_{run_id}"
        base = {"task_type": ATTEMPT_JOB_TASK_TYPE, "attempt_id": run_id}
        await self.status.set_async(job_id, {**base, "status": "started", "detail": "Queued"})
        self._update(run_id, job_id=job_id, worker_pid=os.getpid(), started_at=now_iso(), tries=run.tries + 1, stage="Queued")

        async def work(progress: Callable[[str], Awaitable[None]]) -> dict[str, Any]:
            async def tracked(stage: str) -> None:
                await progress(stage)
                stored = self.get_run(run_id)
                if stored is None or stored.status == "cancelled":  # deleted, or cancelled by another process
                    raise asyncio.CancelledError
                self._update(run_id, stage=stage, status="queued" if stage == WAITING_FOR_WORKER else "processing")
                if on_stage:
                    on_stage(stage)

            return await self._attempt_runner(request, deps, tracked)

        await run_tracked_job(job_id, self.status, base, work, user_error)
        return await self._finish(run_id, await self.status.get_async(job_id) or {})

    async def _finish(self, run_id: str, job: dict[str, Any]) -> Run | None:
        run = self.get_run(run_id)
        if run is None:
            return None
        status = str(job.get("status") or "")
        finished = now_iso()
        if status == "completed":
            outcome = job.get("outcome")
            result_path = job.get("result_path")
            recording_path = job.get("recording_path")
            result: dict[str, Any] | None = None
            if result_path:
                try:
                    result = json.loads(await self.store.read_text(self.container, result_path))
                except (OSError, ValueError) as error:
                    return self._update(run_id, status="failed", stage="Failed", error=RunError(code=ERROR_FAILED, message=f"The result could not be read: {error}"), finished_at=finished)
            quality_failed = outcome == OUTCOME_QUALITY_FAILED
            return self._update(
                run_id,
                status="quality_failed" if quality_failed else "completed",
                stage="Completed",
                outcome=outcome,
                result=result,
                result_path=result_path,
                recording_path=recording_path,
                video_url=self.media_url(recording_path or run.upload_path),
                error=RunError(code=ERROR_QUALITY, message=_quality_message(result)) if quality_failed else None,
                finished_at=finished,
            )
        if status == "cancelled":
            return self._update(run_id, status="cancelled", stage="Cancelled", error=None, finished_at=finished)
        text = str(job.get("error") or "Processing stopped.")
        if text.startswith(f"{ModelUnavailableError.__name__}:"):
            error = RunError(code=ERROR_MODEL_UNAVAILABLE, message=text.removeprefix(f"{ModelUnavailableError.__name__}:").strip())
        elif status == "failed":
            error = RunError(code=ERROR_FAILED, message=text)
        else:
            error = RunError(code=ERROR_INTERRUPTED, message="Processing stopped before it finished. Retry to process the video again.")
        return self._update(run_id, status="failed", stage="Failed", error=error, finished_at=finished)

    def running_here(self, run: Run) -> bool:
        """Whether the run's job is running in this process."""
        task = active_tasks.get(run.job_id or "")
        return task is not None and not task.done()

    async def cancel(self, run_id: str) -> Run:
        """Stop a queued or processing run; a finished run is left as it is."""
        run = self.require_run(run_id)
        if run.status not in ACTIVE_RUN_STATUSES:
            return run
        if run.job_id and self.running_here(run):
            await cancel_job(run.job_id, self.status)
            await self._wait(run)
        elif run.job_id:
            await self.status.set_async(run.job_id, {"status": "cancelled", "detail": "Cancelled"})
        latest = self.get_run(run_id) or run
        if latest.status in ACTIVE_RUN_STATUSES:
            latest = self._update(run_id, status="cancelled", stage="Cancelled", error=None, finished_at=now_iso()) or latest
        return latest

    async def _wait(self, run: Run, timeout_s: float = 30.0) -> None:
        task = active_tasks.get(run.job_id or "")
        if task is not None and not task.done():
            await asyncio.wait([task], timeout=timeout_s)
        await asyncio.sleep(0)  # let the processing coroutine store its final state

    def prepare_retry(self, run_id: str) -> Run:
        """Queue a failed, cancelled or quality-failed run again with the same video."""
        run = self.require_run(run_id)
        if run.status not in RETRY_STATUSES:
            msg = f"A {run.status.replace('_', ' ')} run cannot be retried."
            raise ConflictError(msg)
        if not self.store.resolve(self.container, run.upload_path).is_file():
            msg = "The uploaded video is no longer there, so this run cannot be retried."
            raise ConflictError(msg)
        shutil.rmtree(self._run_dir(run_id) / "processed", ignore_errors=True)
        updated = self._update(
            run_id,
            status="queued",
            stage="Queued",
            error=None,
            result=None,
            outcome=None,
            result_path=None,
            recording_path=None,
            video_url=self.media_url(run.upload_path),
            job_id=f"job_csk_{run_id}_{run.tries + 1}",
            started_at=None,
            finished_at=None,
            worker_pid=os.getpid(),
        )
        return updated or run

    async def delete_run(self, run_id: str) -> None:
        """Delete a run and its files, stopping it first when it is running here."""
        run = self.require_run(run_id)
        if run.status in ACTIVE_RUN_STATUSES and run.job_id and self.running_here(run):
            await cancel_job(run.job_id, self.status)
            await self._wait(run)
        self._run_file(run_id).unlink(missing_ok=True)
        await asyncio.to_thread(shutil.rmtree, self._run_dir(run_id), ignore_errors=True)

    def mark_interrupted(self) -> list[str]:
        """At startup: runs left queued or processing by a process that is gone become failed (``interrupted``)."""
        marked = []
        for run in self.list_runs():
            if run.status not in ACTIVE_RUN_STATUSES:
                continue
            if run.worker_pid and run.worker_pid != os.getpid() and _process_alive(run.worker_pid):
                continue  # another process (such as the command line) is working on it
            self._interrupt(run.id, "Processing stopped because the service restarted. Retry to process the video again.")
            marked.append(run.id)
        if marked:
            logger.warning(f"[workspace] Marked {len(marked)} unfinished run(s) as interrupted")
        return marked

    async def feedback_draft(self, run_id: str, language: LanguageModel | None) -> FeedbackDraftResponse:
        """Draft feedback on a completed run: a tip for each item missed or not checkable, and a short summary.

        The rubric's own lines are used when there is no language model or it fails (``generatedBy: rules``).
        """
        run = self.require_run(run_id)
        if run.status != "completed" or not run.result:
            msg = "Feedback can be drafted once the run has completed."
            raise ConflictError(msg)
        rubric = Rubric.model_validate(run.rubric)
        findings = []
        for item in run.result.get("findings") or []:
            try:
                findings.append(FeedbackFinding.model_validate(item))
            except ValidationError:
                continue
        draft = await draft_feedback(language, rubric, findings, {}, None, log_model_usage)
        return FeedbackDraftResponse(
            summary=draft.summary,
            items=[FeedbackDraftItem(criterion_key=tip.criterion_key, text=tip.text) for tip in draft.tips],
            generated_by=draft.generated_by,
            model=draft.model,
            prompt_version=draft.prompt_version,
        )


def _quality_message(result: dict[str, Any] | None) -> str:
    """What to do about a recording that failed the quality check."""
    quality = (result or {}).get("quality") or {}
    if quality.get("message"):
        return str(quality["message"])
    checks = quality.get("checks") or []
    messages = [str(check["message"]) for check in checks if check.get("passed") is False and check.get("message")]
    return " ".join(messages) if messages else "The recording did not pass the quality check. Please record it again."
