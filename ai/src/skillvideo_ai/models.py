"""Request and response models of the raw pipeline API (``/api/v1/clinical-skills/...``).

A caller stores the recording in the container first, then starts a job here with everything the job needs: the
rubric, where the recording is and where the outputs go. The job writes its outputs under that prefix and reports
their paths when it completes. The app layer (:mod:`skillvideo_ai.workspace`) builds the same request for each run.
JSON is camelCase.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.alias_generators import to_camel

from skillvideo_ai.checklist import MAX_CONTEXT_FILES
from skillvideo_ai.privacy import Subject
from skillvideo_ai.rubric import Outcome, Rubric, ShownBy

ATTEMPT_JOB_TASK_TYPE = "clinical_skills_attempt"
CLIP_JOB_TASK_TYPE = "clinical_skills_clips"
MAX_CLIPS_PER_JOB = 60
MAX_FEEDBACK_FINDINGS = 300
_SAFE_PATH = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/]*$")


class ApiModel(BaseModel):
    """camelCase JSON, unknown fields rejected."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")


class Lane(str, Enum):
    """Why the recording was made; recorded in the result (``practice`` for every run of the app)."""

    PRACTICE = "practice"
    REVIEW = "review"
    CERTIFICATION = "certification"


class Analysis(str, Enum):
    """``media_only`` only prepares the recording (and checks its quality); ``full`` also runs the AI passes."""

    MEDIA_ONLY = "media_only"
    FULL = "full"


def _check_path(value: str) -> str:
    if not _SAFE_PATH.match(value) or ".." in value.split("/") or "//" in value:
        msg = f"'{value}' is not a safe blob path."
        raise ValueError(msg)
    return value


class StorageRef(ApiModel):
    container: str = Field(min_length=3, max_length=63)
    recording_path: str = Field(min_length=1, max_length=1024, description="The uploaded recording, as the caller stored it.")
    output_prefix: str = Field(min_length=1, max_length=1024, description="Folder for this job's outputs; ends with '/'.")

    _paths = field_validator("recording_path", "output_prefix")(_check_path)

    @field_validator("output_prefix")
    @classmethod
    def _folder(cls, value: str) -> str:
        if not value.endswith("/"):
            msg = "outputPrefix must end with '/'."
            raise ValueError(msg)
        return value


class AttemptJobRequest(ApiModel):
    attempt_id: str = Field(min_length=1, max_length=64)
    organization_id: str = Field(default="", max_length=64)
    lane: Lane
    subject: Subject = Subject.REAL_STUDENT
    analysis: Analysis = Analysis.FULL
    storage: StorageRef
    rubric: Rubric
    attempt_code: str | None = Field(default=None, max_length=200, description="Text of the attempt card's QR code.")
    qcpr_path: str | None = Field(default=None, max_length=1024, description="The mannequin's QCPR export (CSV) in the same container.")
    qcpr_offset_s: float | None = Field(default=None, description="QCPR-to-video clock offset; estimated from the video when omitted.")
    learner_audio_channel: int | None = Field(default=None, ge=0, le=7, description="Channel of the learner's clip-on microphone.")
    delete_original: bool = Field(default=True, description="Delete the uploaded original once the processed recording is stored.")
    fail_on_model_outage: bool = Field(
        default=False,
        description=(
            "Fail the job with errorCode 'model_unavailable' when a model cannot be reached (an outage, a rate limit, a refused key), "
            "so it can be run again later, instead of completing with the criteria that model scores left not assessable."
        ),
    )

    @field_validator("qcpr_path")
    @classmethod
    def _qcpr_path(cls, value: str | None) -> str | None:
        return None if value is None else _check_path(value)


class ClipSpec(ApiModel):
    key: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)

    @model_validator(mode="after")
    def _order(self) -> ClipSpec:
        if self.end_s <= self.start_s:
            msg = "A clip must end after it starts."
            raise ValueError(msg)
        return self


class ClipJobRequest(ApiModel):
    """Cut evidence clips, so the cited moments can be kept after the full recording is deleted."""

    attempt_id: str = Field(min_length=1, max_length=64)
    storage: StorageRef
    clips: list[ClipSpec] = Field(min_length=1, max_length=MAX_CLIPS_PER_JOB)
    padding_s: float = Field(default=2.0, ge=0, le=10)


class JobAccepted(ApiModel):
    job_id: str
    status: Literal["started"] = "started"


class JobStatusResponse(ApiModel):
    job_id: str
    attempt_id: str | None = None
    status: Literal["started", "in_progress", "completed", "failed", "cancelled"]
    stage: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    end_time: str | None = None
    error: str | None = None
    error_code: str | None = Field(
        default=None,
        description=(
            "For a failed job that may succeed if run again: 'model_unavailable' (a model could not be reached; see failOnModelOutage) "
            "or 'interrupted' (the job stopped making progress, for example because the server restarted)."
        ),
    )
    result_path: str | None = None
    recording_path: str | None = None
    outcome: str | None = Field(default=None, description="analysed, quality_failed or media_only, once completed.")


class JobCancelResponse(ApiModel):
    job_id: str
    status: str
    message: str


class RubricValidationResponse(ApiModel):
    valid: bool
    reference: str | None = None
    content_hash: str | None = None
    errors: list[str] = Field(default_factory=list)


class ContextFile(ApiModel):
    """A file that helps the model understand the checklist (a session plan, a list of skills); never a source of items."""

    file_name: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1)


class ChecklistRubricRequest(ApiModel):
    """A checklist file to turn into rubrics: ``skill_key`` for one checklist, ``skill_key-<n>`` when the file holds several."""

    file_name: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1)
    # Short enough for the "-<n>" of a file with several checklists to fit the rubric's 64 characters.
    skill_key: str = Field(min_length=1, max_length=60, pattern=r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")
    context_files: list[ContextFile] = Field(default_factory=list, max_length=MAX_CONTEXT_FILES)


class ChecklistRubric(ApiModel):
    """One checklist of the file as a validated rubric, with notes for the uploader (such as items no video can show)."""

    rubric: dict[str, Any]
    reference: str
    content_hash: str
    warnings: list[str] = Field(default_factory=list)


class ChecklistRubricResponse(ApiModel):
    checklists: list[ChecklistRubric]
    warnings: list[str] = Field(default_factory=list, description="Notes about the whole upload, such as a context file that was not used.")
    model: str


class FeedbackFinding(ApiModel):
    """One AI finding as the attempt's ``result.json`` has it; the keys a draft does not use (flags, evidence, runs) are ignored."""

    model_config = ConfigDict(extra="ignore")

    criterion_key: str = Field(min_length=1, max_length=200)
    outcome: Outcome
    reason: str | None = None
    shown_by: ShownBy | None = None
    done: bool | None = None
    explained: bool | None = None


class FeedbackContext(ApiModel):
    """Where the attempt sits in the academic calendar: background for the draft, never a source of observations."""

    session_title: str | None = Field(default=None, max_length=300)
    competencies: list[str] = Field(default_factory=list, max_length=30)


class FeedbackDraftRequest(ApiModel):
    """A reviewed attempt to draft feedback on: the rubric, the AI findings and, optionally, a reviewer's outcomes."""

    rubric: dict[str, Any] = Field(description="The full rubric document; an invalid one is refused (422).")
    findings: Annotated[list[FeedbackFinding], Field(max_length=MAX_FEEDBACK_FINDINGS)] | None = Field(
        default=None,
        description="The AI findings from result.json. Findings for criteria the rubric does not have are ignored.",
    )
    outcomes: Annotated[dict[str, Outcome], Field(max_length=MAX_FEEDBACK_FINDINGS)] | None = Field(
        default=None,
        description="Faculty's outcome per criterion key; it replaces the AI's.",
    )
    context: FeedbackContext | None = None


class FeedbackDraftItem(ApiModel):
    criterion_key: str
    text: str


class FeedbackDraftResponse(ApiModel):
    """A draft for faculty to edit: a summary, and a tip for each item missed or not checkable, critical first."""

    summary: str
    items: list[FeedbackDraftItem]
    generated_by: Literal["model", "rules"] = Field(description="'rules' when the rubric's own lines were used because the language model could not be.")
    model: str | None = Field(default=None, description="The language model that wrote the draft; null when the rules did.")
    prompt_version: str


class CompetencyCheckItem(ApiModel):
    """A skill mapped to a competency code, with the code's text in the curriculum version that applies."""

    key: str = Field(min_length=1, max_length=100)
    skill: str = Field(min_length=1, max_length=300)
    code: str = Field(min_length=1, max_length=40)
    description: str = Field(default="", max_length=2000)
    curriculum: str = Field(default="", max_length=200)


class CompetencyCheckRequest(ApiModel):
    items: list[CompetencyCheckItem] = Field(min_length=1, max_length=60)


class CompetencyCheckResult(ApiModel):
    key: str
    verdict: Literal["matches", "different", "unsure", "unchecked"] = Field(description="'unchecked' when no model could check it")
    reason: str


class CompetencyCheckResponse(ApiModel):
    results: list[CompetencyCheckResult]
    model: str | None = Field(default=None, description="The language model that checked the mappings; null when none did.")
    prompt_version: str
