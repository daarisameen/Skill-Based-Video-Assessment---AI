"""Versioned skill rubrics: the contract between whoever writes the checklist and the pipeline.

A rubric lists the steps of a skill and the criteria scored in each step.
Every criterion states its evidence type, which decides how the fusion
rules combine what was seen, heard and measured, and carries the
faculty-written feedback line for each outcome. A checklist rubric's criteria
also say how the item is shown in a skill lab (``shown_by``: doing, saying,
explaining, or doing and explaining), which fixes the evidence type, and the
rubric may say whom the mannequin stands in for (``scenario``). A criterion may
also name the items that must be done before it, when the order matters
(``after``). All three are left out of the hash when unset, so rubrics stored
before them keep their hash.
Each job is sent the whole rubric document (the app keeps it with the skill and
the run), so the pipeline never depends on a rubric it was not given.
"""

from __future__ import annotations

import hashlib
import json
import re
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.alias_generators import to_camel

RUBRICS_DIR = Path(__file__).parent / "rubrics"
_KEY_PATTERN = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")


class Outcome(str, Enum):
    """The three outcomes a criterion can have; missing evidence is never a pass or a fail."""

    PERFORMED = "performed"
    NOT_PERFORMED = "not_performed"
    NOT_ASSESSABLE = "not_assessable"


class EvidenceType(str, Enum):
    """Which evidence a criterion is scored on."""

    SEEN = "seen"
    HEARD = "heard"
    BOTH = "both"
    MEASURED = "measured"


class CombineRule(str, Enum):
    """For criteria scored on both seen and heard evidence."""

    ALL = "all"
    ANY = "any"


class SpeechMatch(str, Enum):
    """How a spoken check is matched to the transcript."""

    PHRASES = "phrases"  # one of the rubric's phrases, word for word
    MEANING = "meaning"  # the language model finds lines that mean the same; the phrases are examples


class ShownBy(str, Enum):
    """How a learner shows an item in a skill lab, where the patient is a mannequin standing in for the real one.

    Explaining shows knowledge and doing shows skill, so the result keeps them apart: an item the mannequin cannot
    show is credited as explained, never as done, and explaining an action the mannequin does allow is not doing it.
    Each value fixes the criterion's evidence type (see ``EVIDENCE_FOR``).
    """

    DOING = "doing"  # a hands-on action the mannequin allows: it must be seen; saying it is not doing it
    SAYING = "saying"  # done by speaking: introducing yourself, explaining the procedure, getting consent
    EXPLAINING = "explaining"  # cannot be done on a mannequin: explaining it (or acting it out) shows it
    DOING_AND_EXPLAINING = "doing_and_explaining"  # the action, plus explaining the part a mannequin cannot show


# The evidence each way of showing an item is scored on, and how seen and heard combine.
EVIDENCE_FOR: dict[ShownBy, tuple[EvidenceType, CombineRule]] = {
    ShownBy.DOING: (EvidenceType.SEEN, CombineRule.ALL),
    ShownBy.SAYING: (EvidenceType.HEARD, CombineRule.ALL),
    ShownBy.EXPLAINING: (EvidenceType.BOTH, CombineRule.ANY),
    ShownBy.DOING_AND_EXPLAINING: (EvidenceType.BOTH, CombineRule.ALL),
}


class CameraView(str, Enum):
    """Camera position prescribed by the capture station."""

    OVERHEAD = "overhead"
    SIDE_CHEST_HEIGHT = "side_chest_height"
    OTHER = "other"


class MeasureSignal(str, Enum):
    """Signals computed in code that a measured criterion can use."""

    COMPRESSION_RATE = "compression_rate"
    COMPRESSION_PAUSE = "compression_pause"
    COMPRESSION_DEPTH = "compression_depth"
    COMPRESSION_RECOIL = "compression_recoil"
    STEP_DURATION = "step_duration"
    ZONE_EXITS = "zone_exits"


class RubricModel(BaseModel):
    """Base for rubric parts: camelCase JSON, strict fields, immutable."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid", frozen=True)


def _check_key(value: str) -> str:
    if not _KEY_PATTERN.match(value):
        msg = f"'{value}' must be lowercase letters, digits, '-' or '_'."
        raise ValueError(msg)
    return value


class VisualCheck(RubricModel):
    question: str = Field(min_length=5, description="Yes/no question the vision pass answers for the step clip.")
    performed_when: str = Field(min_length=5, description="What must be visible for the action to count as performed.")


class SpokenCheck(RubricModel):
    description: str = Field(min_length=3, description="What the learner should say.")
    phrases: list[str] = Field(min_length=1, description="Phrases that count, matched case-insensitively in the learner's speech.")
    match: SpeechMatch = Field(
        default=SpeechMatch.PHRASES,
        description="'phrases': only the phrases count. 'meaning': any line the language model finds means the same also counts.",
    )


class MeasureCheck(RubricModel):
    signal: MeasureSignal
    min: float | None = None
    max: float | None = None
    min_share: float | None = Field(default=None, ge=0.0, le=1.0, description="For rate, depth and recoil: share of samples that must meet the range.")
    zone: str | None = Field(default=None, description="For zone_exits: the mat zone the tracked hands must stay in.")

    @model_validator(mode="after")
    def _check_bounds(self) -> MeasureCheck:
        if self.min is None and self.max is None and self.signal is not MeasureSignal.COMPRESSION_RECOIL:
            msg = f"Measure '{self.signal.value}' needs a min or a max."
            raise ValueError(msg)
        if self.min is not None and self.max is not None and self.min > self.max:
            msg = "min must not exceed max."
            raise ValueError(msg)
        if self.signal is MeasureSignal.ZONE_EXITS and not self.zone:
            msg = "zone_exits needs a zone."
            raise ValueError(msg)
        return self


class FeedbackLines(RubricModel):
    """Faculty-written feedback, one line per outcome."""

    performed: str = Field(min_length=3)
    not_performed: str = Field(min_length=3)
    not_assessable: str = Field(min_length=3)

    def for_outcome(self, outcome: Outcome) -> str:
        """The line for ``outcome``."""
        return {
            Outcome.PERFORMED: self.performed,
            Outcome.NOT_PERFORMED: self.not_performed,
            Outcome.NOT_ASSESSABLE: self.not_assessable,
        }[outcome]


class Criterion(RubricModel):
    key: str
    step_key: str
    title: str = Field(min_length=3)
    evidence: EvidenceType
    critical: bool = False
    combine: CombineRule = CombineRule.ALL
    visual: VisualCheck | None = None
    spoken: SpokenCheck | None = None
    measure: MeasureCheck | None = None
    feedback: FeedbackLines
    shown_by: ShownBy | None = Field(
        default=None,
        description="How the item is shown in a skill lab (checklist rubrics). Unset: the evidence type alone decides, as before.",
    )
    after: list[str] = Field(
        default_factory=list,
        description="Keys of the items that must be done before this one, when the order matters. Empty: any order.",
    )

    _validate_key = field_validator("key", "step_key")(_check_key)

    @field_validator("after")
    @classmethod
    def _check_after_keys(cls, value: list[str]) -> list[str]:
        for key in value:
            _check_key(key)
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def _check_evidence(self) -> Criterion:
        if self.shown_by is not None:
            evidence, combine = EVIDENCE_FOR[self.shown_by]
            if self.evidence is not evidence or (evidence is EvidenceType.BOTH and self.combine is not combine):
                rule = f" with combine '{combine.value}'" if evidence is EvidenceType.BOTH else ""
                msg = f"Criterion '{self.key}': an item shown by {self.shown_by.value} needs evidence '{evidence.value}'{rule}."
                raise ValueError(msg)
        needs_visual = self.evidence in {EvidenceType.SEEN, EvidenceType.BOTH}
        needs_spoken = self.evidence in {EvidenceType.HEARD, EvidenceType.BOTH}
        needs_measure = self.evidence is EvidenceType.MEASURED
        if needs_visual != (self.visual is not None):
            msg = f"Criterion '{self.key}': a visual check is {'required' if needs_visual else 'not allowed'} for evidence '{self.evidence.value}'."
            raise ValueError(msg)
        if needs_spoken != (self.spoken is not None):
            msg = f"Criterion '{self.key}': a spoken check is {'required' if needs_spoken else 'not allowed'} for evidence '{self.evidence.value}'."
            raise ValueError(msg)
        if needs_measure != (self.measure is not None):
            msg = f"Criterion '{self.key}': a measure is {'required' if needs_measure else 'not allowed'} for evidence '{self.evidence.value}'."
            raise ValueError(msg)
        return self


class Step(RubricModel):
    key: str
    title: str = Field(min_length=3)
    description: str = Field(min_length=5, description="What the step looks like on camera, for the step-finding pass.")

    _validate_key = field_validator("key")(_check_key)


ARUCO_MARKER_IDS = 50  # the mat is printed from ArUco DICT_4X4_50 (signals/markers.py)


class MatSpec(RubricModel):
    width_cm: float = Field(gt=0)
    height_cm: float = Field(gt=0)
    marker_centres_cm: dict[str, tuple[float, float]]
    zones: dict[str, list[tuple[float, float]]]

    @field_validator("marker_centres_cm")
    @classmethod
    def _four_markers(cls, value: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        if len(value) < 4:  # noqa: PLR2004
            msg = "A capture mat needs four corner markers."
            raise ValueError(msg)
        ids = []
        for key in value:
            if not (key.isascii() and key.isdigit()) or int(key) >= ARUCO_MARKER_IDS:
                msg = f"Mat marker '{key}' must be an ArUco id from 0 to {ARUCO_MARKER_IDS - 1} (DICT_4X4_50)."
                raise ValueError(msg)
            ids.append(int(key))
        if len(set(ids)) != len(ids):
            msg = "Each mat marker needs its own ArUco id."
            raise ValueError(msg)
        return value


class CaptureSpec(RubricModel):
    view: CameraView
    # Faces are never blurred. Kept, and ignored, so rubrics written when they were still load.
    face_blur: bool = Field(default=False, description="Ignored: faces are never blurred.")
    requires_mat: bool = False
    mat: MatSpec | None = None
    min_duration_s: float = Field(default=10.0, gt=0)
    max_duration_s: float = Field(default=600.0, gt=0)
    min_width_px: int = Field(default=640, gt=0)
    min_fps: float = Field(default=15.0, gt=0)
    check_hands: bool = Field(default=True, description="Fail the quality gate when the hands are out of view (when hands can be measured).")
    instructions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_mat(self) -> CaptureSpec:
        if self.requires_mat and self.mat is None:
            msg = "requires_mat is set but no mat layout is given."
            raise ValueError(msg)
        if self.min_duration_s >= self.max_duration_s:
            msg = "min_duration_s must be shorter than max_duration_s."
            raise ValueError(msg)
        return self


class Rubric(RubricModel):
    schema_version: Literal[1] = 1
    skill_key: str
    title: str = Field(min_length=3)
    version: int = Field(ge=1)
    competency_codes: list[str] = Field(default_factory=list)
    capture: CaptureSpec
    steps: list[Step] = Field(min_length=1)
    criteria: list[Criterion] = Field(min_length=1)
    notes: str | None = None
    scenario: str | None = Field(
        default=None,
        max_length=400,
        description="Who the mannequin stands in for and the setting, such as 'a 4-year-old child, with a parent present'. The models are told it.",
    )

    _validate_key = field_validator("skill_key")(_check_key)

    @model_validator(mode="after")
    def _check_references(self) -> Rubric:
        step_keys = [step.key for step in self.steps]
        if len(set(step_keys)) != len(step_keys):
            msg = "Step keys must be unique."
            raise ValueError(msg)
        criterion_keys = [criterion.key for criterion in self.criteria]
        if len(set(criterion_keys)) != len(criterion_keys):
            msg = "Criterion keys must be unique."
            raise ValueError(msg)
        unknown = sorted({criterion.step_key for criterion in self.criteria} - set(step_keys))
        if unknown:
            msg = f"Criteria refer to unknown steps: {', '.join(unknown)}."
            raise ValueError(msg)
        zones = set(self.capture.mat.zones) if self.capture.mat else set()
        for criterion in self.criteria:
            if criterion.measure and criterion.measure.signal is MeasureSignal.ZONE_EXITS and criterion.measure.zone not in zones:
                msg = f"Criterion '{criterion.key}' uses zone '{criterion.measure.zone}', which the capture mat does not define."
                raise ValueError(msg)
            for key in criterion.after:
                if key == criterion.key:
                    msg = f"Criterion '{key}' cannot come after itself."
                    raise ValueError(msg)
                if key not in criterion_keys:
                    msg = f"Criterion '{criterion.key}' must come after '{key}', which is not in the rubric."
                    raise ValueError(msg)
        _check_order_has_no_cycle({criterion.key: criterion.after for criterion in self.criteria})
        return self

    def step(self, key: str) -> Step:
        """The step with ``key``."""
        for step in self.steps:
            if step.key == key:
                return step
        msg = f"Unknown step '{key}'."
        raise KeyError(msg)

    def criterion(self, key: str) -> Criterion:
        """The criterion with ``key``."""
        for criterion in self.criteria:
            if criterion.key == key:
                return criterion
        msg = f"Unknown criterion '{key}'."
        raise KeyError(msg)

    def criteria_for_step(self, step_key: str) -> list[Criterion]:
        """Criteria scored in ``step_key``, in rubric order."""
        return [criterion for criterion in self.criteria if criterion.step_key == step_key]

    def content_hash(self) -> str:
        """SHA-256 of the canonical JSON, stored with every result for the audit trail.

        Options added after the first rubrics were published are left out while they hold their default,
        so an unchanged rubric keeps its hash.
        """
        document = self.model_dump(mode="json", by_alias=True)
        if document["capture"].get("checkHands") is True:
            del document["capture"]["checkHands"]
        if document.get("scenario") is None:
            document.pop("scenario", None)
        for criterion in document["criteria"]:
            spoken = criterion.get("spoken")
            if spoken and spoken.get("match") == SpeechMatch.PHRASES.value:
                del spoken["match"]
            if criterion.get("shownBy") is None:
                criterion.pop("shownBy", None)
            if not criterion.get("after"):
                criterion.pop("after", None)
        canonical = json.dumps(document, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def reference(self) -> str:
        """Short identifier such as ``bls-adult-mannequin@v3``."""
        return f"{self.skill_key}@v{self.version}"


def _check_order_has_no_cycle(after: dict[str, list[str]]) -> None:
    """Order rules must leave some item free to come first: 'a after b' and 'b after a' cannot both hold."""
    state: dict[str, int] = {}  # 1 while its predecessors are being followed, 2 once they are all clear

    def visit(key: str, path: list[str]) -> None:
        if state.get(key) == 2:  # noqa: PLR2004
            return
        if state.get(key) == 1:
            loop = [*path[path.index(key) :], key]
            msg = f"The order rules go round in a circle: {' after '.join(loop)}."
            raise ValueError(msg)
        state[key] = 1
        for before in after.get(key, ()):
            visit(before, [*path, key])
        state[key] = 2

    for key in after:
        visit(key, [])


def load_bundled_rubric(name: str) -> Rubric:
    """Load a rubric shipped with the package, e.g. ``bls-adult-mannequin.v1``."""
    path = RUBRICS_DIR / f"{name}.json"
    if not path.is_file():
        available = sorted(p.stem for p in RUBRICS_DIR.glob("*.json"))
        msg = f"No bundled rubric '{name}'. Available: {', '.join(available)}."
        raise FileNotFoundError(msg)
    return Rubric.model_validate_json(path.read_text(encoding="utf-8"))
