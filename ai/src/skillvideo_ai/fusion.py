"""Evidence fusion: rubric rules in code turn observations into outcomes.

The models only describe what they saw and heard. These rules decide each
criterion's outcome from the evidence type the rubric gives it:

- seen: the majority over the step-inspection runs; runs that disagree make
  the criterion uncertain, and "performed" needs an interval inside the
  inspected clip. A step pass A did not find is "not performed" (uncertain),
  unless it was inspected again over the whole recording: then those runs
  decide, and "performed" stays uncertain because pass A did not see it.
- heard: one of the rubric's phrases in the learner's own speech, in the
  step's time window; an instructor's prompt never counts for the learner.
  A check matched by meaning also counts the transcript lines the language
  model pointed at; without that answer only its phrases count, and finding
  none of them leaves the criterion not assessable.
- both: seen and heard combined by the rubric's rule (all / any); a seen-heard
  conflict is flagged for faculty review. Under "all" a conflict decides the
  outcome, so it is uncertain. Under "any" either one is enough: "performed"
  is as sure as the surer of the two that showed it, and the other not
  showing it does not make it uncertain.
- measured: thresholds on signals computed in code (compression rate, pauses,
  QCPR depth and recoil, step timing, mat zones).

Whatever the type, "performed" without an evidence interval becomes
"not assessable": no clip, no credit.

Checklist rubrics also say how each item is shown in a skill lab, where the
patient is a mannequin (``Criterion.shown_by``). Explaining shows knowledge and
doing shows skill, so each finding then reports both, ``done`` and
``explained``, and the outcome follows the item:

- doing: decided by what was seen. Explaining the action is reported, but it
  is never doing it.
- saying: decided by what was heard, as above.
- explaining: a mannequin cannot show it, so explaining it (or visibly doing
  it) is enough, and not explaining it is "not performed" whatever the camera
  shows: the camera not seeing it is expected.
- doing and explaining: both are needed. Done but not explained, or explained
  but seen not done, is "not performed", reported as such; explained while
  the video could not tell whether it was done stays open ("not assessable",
  uncertain).

Explanations may come at any time (students often explain before they start),
so only spoken steps are held to their step's time.

Learners read each reason, so an uncertain outcome's reason says what made it
uncertain: what the inspections that disagreed found, why the speaker could
not be told, that the words came outside the step.

Every finding also answers, in plain words, the questions faculty ask of any
AI judgement before relying on it (``EvidenceCheck``): what exactly was
observed, at what time (the evidence intervals), whether the action was in full
view, whether any evidence contradicts the judgement, whether the evidence is
enough, and whether a faculty member needs to look. A second model's opinion
is never what settles these: they come from the rules, the coverage of the
evidence and the agreement between the separate looks at the video.

When the rubric says an item must come after others (``Criterion.after``),
the times it and they were first done are compared, and an item done before
an item that should come first is reported as done out of order. Items shown
by explaining have no place in the order: students often explain before they
start.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from skillvideo_ai.rubric import CombineRule, Criterion, EvidenceType, MeasureSignal, Outcome, Rubric, ShownBy, SpeechMatch

if TYPE_CHECKING:
    from skillvideo_ai.signals.compression import CompressionAnalysis
    from skillvideo_ai.signals.qcpr import QcprSummary

STEP_FOUND = "found"
STEP_ABSENT = "absent"
STEP_NOT_VISIBLE = "not_visible"
SEEN_PERFORMED = "performed"
SEEN_NOT_PERFORMED = "not_performed"
SEEN_CANNOT_SEE = "cannot_see"
SPEAKER_LEARNER = "learner"
SPEAKER_OTHER = "other"
SPEAKER_UNKNOWN = "unknown"
ATTRIBUTION_BY_CHANNEL = "channel"  # speech.ATTRIBUTION_CHANNEL; speech imports this module
ATTRIBUTION_BY_CONTENT = "content"  # speech.ATTRIBUTION_CONTENT: who spoke, from what was said

INTERVAL_TOLERANCE_S = 0.5
SPEECH_WINDOW_PADDING_S = 5.0
STEP_BOUNDARY_TOLERANCE_S = 2.0
DEFAULT_MIN_SHARE = 0.7
DEFAULT_RECOIL_SHARE = 0.8
ORDER_TOLERANCE_S = 2.0  # actions this close together are not called out of order
VIEW_FULL = "full"
VIEW_PARTIAL = "partial"
VIEW_NONE = "none"
ORDER_IN_ORDER = "in_order"
ORDER_OUT_OF_ORDER = "out_of_order"
ORDER_UNKNOWN = "unknown"
# The inspection model's answer to "was the action in full view?"
_MODEL_VIEW = {"clear": VIEW_FULL, "partial": VIEW_PARTIAL, "hidden": VIEW_NONE}
# What one inspection run found, in the order a reason lists them.
_RUN_FOUND = {Outcome.PERFORMED: "saw it done", Outcome.NOT_PERFORMED: "found it not done", Outcome.NOT_ASSESSABLE: "could not tell"}
_UNATTRIBUTED = {
    ATTRIBUTION_BY_CHANNEL: "The microphone channels did not show clearly whether the learner said it.",
    ATTRIBUTION_BY_CONTENT: "It was not clear from the conversation whether the learner said it.",
}
_UNATTRIBUTED_NO_CHANNEL = "The recording has no separate microphone channel for the learner, so it is not certain the learner said it."
_ANSWER = {Outcome.PERFORMED: True, Outcome.NOT_PERFORMED: False, Outcome.NOT_ASSESSABLE: None}
_COMBINE_RULE = {CombineRule.ALL: "This item needs both the action and the words.", CombineRule.ANY: "Either the action or the words is enough for this item."}


@dataclass(frozen=True)
class StepFinding:
    """Pass A's answer for one step."""

    step_key: str
    status: str
    start_s: float | None = None
    end_s: float | None = None
    note: str = ""


@dataclass(frozen=True)
class Observation:
    """Pass B's answer for one criterion in one run."""

    criterion_key: str
    status: str
    start_s: float | None = None
    end_s: float | None = None
    description: str = ""
    view: str | None = None  # the model's "clear", "partial" or "hidden"; None when it did not say


@dataclass(frozen=True)
class Utterance:
    """One timed piece of speech with its attributed speaker.

    ``text`` is what was said, as spoken (Indian languages in Latin script, or in their own script from Whisper);
    ``english`` its English meaning when it was not said in English, else empty.
    """

    start_s: float
    end_s: float
    text: str
    speaker: str = SPEAKER_UNKNOWN
    english: str = ""


@dataclass(frozen=True)
class Evidence:
    """A cited interval supporting an outcome. ``english`` glosses a quote that was not said in English."""

    start_s: float
    end_s: float
    modality: str
    note: str = ""
    english: str = ""

    def to_dict(self) -> dict[str, object]:
        """Serialise for the job result."""
        data: dict[str, object] = {"startS": round(self.start_s, 2), "endS": round(self.end_s, 2), "modality": self.modality, "note": self.note}
        if self.english:
            data["english"] = self.english
        return data


@dataclass(frozen=True)
class OrderCheck:
    """Whether an item the rubric orders after others was done after them.

    ``status`` is in_order, out_of_order, or unknown when it or an item before it was not seen done; ``done_before``
    lists the items it was done before although they should come first.
    """

    status: str
    note: str
    done_before: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Serialise for the job result."""
        return {"status": self.status, "note": self.note, "doneBefore": list(self.done_before)}


@dataclass(frozen=True)
class EvidenceCheck:
    """The questions faculty ask of any AI judgement, answered in plain words.

    What exactly was observed (``observed``), at what time (the finding's evidence), whether the action was in full view
    (``view``: full, partial, none, or None when nothing had to be seen), what contradicts the judgement, what is missing
    for it (``gaps``), whether the evidence is enough (``sufficient``), and whether a faculty member needs to look.
    """

    observed: str
    view: str | None
    contradictions: tuple[str, ...]
    gaps: tuple[str, ...]
    sufficient: bool
    needs_faculty: bool
    faculty_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialise for the job result."""
        return {
            "observed": self.observed,
            "view": self.view,
            "contradictions": list(self.contradictions),
            "gaps": list(self.gaps),
            "sufficient": self.sufficient,
            "needsFaculty": self.needs_faculty,
            "facultyReasons": list(self.faculty_reasons),
        }


@dataclass(frozen=True)
class CriterionFinding:
    """The fused outcome for one criterion.

    For an item with ``shown_by`` (checklist rubrics), ``done`` and ``explained`` say what was seen done and what was
    heard said or explained: true, false, or None when it could not be told or is not part of the item. ``view`` says
    how well the action could be seen (full, partial, none; None when nothing had to be seen or the model did not
    say), ``order`` whether it was done after the items the rubric puts before it, and ``check`` answers faculty's
    questions about the evidence.
    """

    criterion_key: str
    outcome: Outcome
    uncertain: bool
    flags: tuple[str, ...]
    evidence: tuple[Evidence, ...]
    runs: tuple[str, ...]
    reason: str
    shown_by: ShownBy | None = None
    done: bool | None = None
    explained: bool | None = None
    view: str | None = None
    order: OrderCheck | None = None
    check: EvidenceCheck | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialise for the job result."""
        data: dict[str, object] = {
            "criterionKey": self.criterion_key,
            "outcome": self.outcome.value,
            "uncertain": self.uncertain,
            "flags": list(self.flags),
            "evidence": [item.to_dict() for item in self.evidence],
            "runs": list(self.runs),
            "reason": self.reason,
        }
        if self.shown_by is not None:
            data.update({"shownBy": self.shown_by.value, "done": self.done, "explained": self.explained})
        if self.view is not None:
            data["view"] = self.view
        if self.order is not None:
            data["order"] = self.order.to_dict()
        if self.check is not None:
            data["check"] = self.check.to_dict()
        return data


@dataclass
class FusionInputs:
    """Everything the rules read. ``None`` for a modality means it was not available."""

    rubric: Rubric
    duration_s: float
    steps: dict[str, StepFinding] | None
    vision_unavailable_reason: str | None = None
    runs: list[dict[str, Observation]] = field(default_factory=list)
    clip_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    rechecked_steps: set[str] = field(default_factory=set)  # absent steps inspected over the whole recording
    utterances: list[Utterance] | None = None
    speech_unavailable_reason: str | None = None
    speaker_attribution: str = "none"
    speech_matches: dict[str, list[int]] | None = None  # criterion -> utterance indexes, for checks matched by meaning
    speech_matching_unavailable_reason: str | None = None
    compressions: CompressionAnalysis | None = None
    qcpr: QcprSummary | None = None
    zone_exits: dict[str, int] | None = None


@dataclass(frozen=True)
class _Partial:
    outcome: Outcome
    uncertain: bool
    flags: tuple[str, ...]
    evidence: tuple[Evidence, ...]
    reason: str
    runs: tuple[str, ...] = ()
    view: str | None = None


def normalise_text(text: str) -> str:
    """Lowercase words separated by single spaces, for phrase matching.

    Letters of every script count, with their marks, so words in Hindi, Kannada or Tamil script keep their vowel
    signs and match as whole words; everything else separates words.
    """
    folded = unicodedata.normalize("NFC", text).casefold()
    kept = "".join(char if unicodedata.category(char)[0] in "LMN" else " " for char in folded)
    return " ".join(kept.split())


def phrase_in(text: str, phrase: str) -> bool:
    """True when ``phrase`` occurs in ``text`` as whole words."""
    needle = normalise_text(phrase)
    return bool(needle) and f" {needle} " in f" {normalise_text(text)} "


def _said(utterance: Utterance, phrase: str) -> bool:
    """True when the line, or its English meaning, has ``phrase`` in it."""
    return phrase_in(utterance.text, phrase) or (bool(utterance.english) and phrase_in(utterance.english, phrase))


def _quote(utterance: Utterance) -> str:
    """The words as said, with their English meaning when they were not said in English."""
    gloss = utterance.english.strip()
    return f'"{utterance.text}" ({gloss})' if gloss and normalise_text(gloss) != normalise_text(utterance.text) else f'"{utterance.text}"'


def _supporting_view(observations: list[Observation | None], outcomes: list[Outcome], outcome: Outcome) -> str | None:
    """How well the runs behind ``outcome`` could see the action: full, partial, none, or None when they did not say."""
    if outcome is Outcome.NOT_ASSESSABLE:
        could_not_see = sum(1 for item in observations if item is None or item.status == SEEN_CANNOT_SEE)
        return VIEW_NONE if could_not_see * 2 > len(observations) else None
    views = [_MODEL_VIEW.get(item.view or "") for item, result in zip(observations, outcomes) if item is not None and result is outcome]
    known = [view for view in views if view]
    if not known:
        return None
    return VIEW_FULL if all(view == VIEW_FULL for view in known) else VIEW_PARTIAL


def _interval_ok(observation: Observation, bounds: tuple[float, float] | None) -> bool:
    if observation.start_s is None or observation.end_s is None or observation.end_s < observation.start_s:
        return False
    if bounds is None:
        return True
    low, high = bounds
    return observation.start_s >= low - INTERVAL_TOLERANCE_S and observation.end_s <= high + INTERVAL_TOLERANCE_S


def _merge(evidence: list[Evidence]) -> tuple[Evidence, ...]:
    merged: list[Evidence] = []
    for item in sorted(evidence, key=lambda e: (e.modality, e.start_s)):
        last = merged[-1] if merged else None
        if last and last.modality == item.modality and item.start_s <= last.end_s:
            note, english = (last.note, last.english) if last.note else (item.note, item.english)
            merged[-1] = Evidence(last.start_s, max(last.end_s, item.end_s), last.modality, note, english)
        else:
            merged.append(item)
    return tuple(sorted(merged, key=lambda e: e.start_s))


def _seen(criterion: Criterion, data: FusionInputs) -> _Partial:
    if data.steps is None:
        reason = data.vision_unavailable_reason or "The vision passes did not run."
        return _Partial(Outcome.NOT_ASSESSABLE, uncertain=False, flags=("vision_unavailable",), evidence=(), reason=reason)
    step = data.steps.get(criterion.step_key)
    if step is None or step.status == STEP_NOT_VISIBLE:
        return _Partial(Outcome.NOT_ASSESSABLE, uncertain=True, flags=("step_not_visible",), evidence=(), reason="The step could not be seen in the recording.", view=VIEW_NONE)
    rechecked = step.status == STEP_ABSENT and criterion.step_key in data.rechecked_steps
    if step.status == STEP_ABSENT and not rechecked:
        return _Partial(Outcome.NOT_PERFORMED, uncertain=True, flags=("step_absent",), evidence=(), reason="The step was not found anywhere in the attempt.")

    bounds = data.clip_bounds.get(criterion.step_key)
    run_outcomes: list[Outcome] = []
    run_evidence: list[list[Evidence]] = []
    run_observations: list[Observation | None] = []
    invalid_interval = False
    for run in data.runs:
        observation = run.get(criterion.key)
        run_observations.append(observation)
        if observation is None or observation.status == SEEN_CANNOT_SEE:
            run_outcomes.append(Outcome.NOT_ASSESSABLE)
            run_evidence.append([])
            continue
        outcome = Outcome.PERFORMED if observation.status == SEEN_PERFORMED else Outcome.NOT_PERFORMED
        if _interval_ok(observation, bounds):
            run_evidence.append([Evidence(float(observation.start_s), float(observation.end_s), "seen", observation.description)])  # type: ignore[arg-type]
        else:
            run_evidence.append([])
            if outcome is Outcome.PERFORMED:
                invalid_interval = True
                outcome = Outcome.NOT_ASSESSABLE
        run_outcomes.append(outcome)

    if not run_outcomes:
        return _Partial(Outcome.NOT_ASSESSABLE, uncertain=True, flags=("not_inspected",), evidence=(), reason="The step was found but not inspected.")
    counts = Counter(run_outcomes)
    top, top_count = counts.most_common(1)[0]
    flags: list[str] = []
    if invalid_interval:
        flags.append("no_evidence_interval")
    disagree = len(counts) > 1
    if disagree:
        flags.append("runs_disagree")
    majority = top_count * 2 > len(run_outcomes)
    outcome = top if majority else Outcome.NOT_ASSESSABLE
    evidence = [item for result, items in zip(run_outcomes, run_evidence) if result is outcome for item in items]
    summary = f"{top_count} of {len(run_outcomes)} inspections: {top.value.replace('_', ' ')}"
    found = {result: f"{counts[result]} {words}" for result, words in _RUN_FOUND.items() if counts[result]}
    if not majority:
        reason = f"The inspections did not agree: {', '.join(found.values())}."
    elif disagree:
        reason = f"{summary}; {', '.join(text for result, text in found.items() if result is not top)}."
    else:
        reason = f"{summary}."
    uncertain = disagree
    if rechecked:
        flags.insert(0, "step_rechecked")
        reason = f"The step was not found at first, so the whole recording was inspected. {reason}"
        # Pass A looked for the step and did not find it, so seeing the action now is one pass against the other.
        uncertain = disagree or outcome is Outcome.PERFORMED
    return _Partial(
        outcome,
        uncertain=uncertain,
        flags=tuple(flags),
        evidence=_merge(evidence),
        reason=reason,
        runs=tuple(o.value for o in run_outcomes),
        view=_supporting_view(run_observations, run_outcomes, outcome),
    )


def _speech_window(criterion: Criterion, data: FusionInputs) -> tuple[float, float] | None:
    if not data.steps:
        return None
    step = data.steps.get(criterion.step_key)
    if not step or step.status != STEP_FOUND or step.start_s is None or step.end_s is None:
        return None
    return step.start_s - SPEECH_WINDOW_PADDING_S, step.end_s + SPEECH_WINDOW_PADDING_S


def _heard(criterion: Criterion, data: FusionInputs, *, in_step: bool = True) -> _Partial:
    """What the learner said for ``criterion``.

    That is its spoken check, or, for an item without one, the lines the language model matched to it. ``in_step``
    holds the words to the step's time; explanations may come at any time.
    """
    if data.utterances is None:
        reason = data.speech_unavailable_reason or "Speech was not transcribed."
        return _Partial(Outcome.NOT_ASSESSABLE, uncertain=False, flags=("speech_unavailable",), evidence=(), reason=reason)
    if not data.utterances:
        return _Partial(Outcome.NOT_ASSESSABLE, uncertain=True, flags=("no_speech",), evidence=(), reason="No speech was heard in the recording.")
    phrases = criterion.spoken.phrases if criterion.spoken else []
    matched = {index for index, u in enumerate(data.utterances) if any(_said(u, p) for p in phrases)}
    if criterion.spoken is None or criterion.spoken.match is SpeechMatch.MEANING:
        if data.speech_matches is not None:
            matched.update(index for index in data.speech_matches.get(criterion.key, ()) if 0 <= index < len(data.utterances))
        elif not matched:
            reason = data.speech_matching_unavailable_reason or "What was said could not be matched by meaning."
            return _Partial(Outcome.NOT_ASSESSABLE, uncertain=True, flags=("speech_matching_unavailable",), evidence=(), reason=reason)
    window = _speech_window(criterion, data) if in_step else None
    matches = [u for index, u in enumerate(data.utterances) if index in matched]
    in_window = [u for u in matches if window is None or (u.end_s >= window[0] and u.start_s <= window[1])]
    candidates = in_window or matches
    flags: list[str] = []
    if candidates and not in_window:
        flags.append("outside_step_window")
    learner = [u for u in candidates if u.speaker == SPEAKER_LEARNER]
    unknown = [u for u in candidates if u.speaker == SPEAKER_UNKNOWN]
    others = [u for u in candidates if u.speaker == SPEAKER_OTHER]
    credited = learner or unknown
    if credited:
        reason = f"Heard {_quote(credited[0])}."
        if "outside_step_window" in flags:
            reason += " It was said outside the time of this step."
        if not learner:
            flags.append("speaker_unattributed")
            reason += " " + _UNATTRIBUTED.get(data.speaker_attribution, _UNATTRIBUTED_NO_CHANNEL)
        evidence = [Evidence(u.start_s, u.end_s, "heard", u.text, u.english.strip()) for u in credited]
        return _Partial(Outcome.PERFORMED, uncertain=bool(flags), flags=tuple(flags), evidence=_merge(evidence), reason=reason)
    if others:
        flags.append("said_by_other_speaker")
        return _Partial(Outcome.NOT_PERFORMED, uncertain=True, flags=tuple(flags), evidence=(), reason="Only another speaker said it; it does not count for the learner.")
    return _Partial(Outcome.NOT_PERFORMED, uncertain=False, flags=(), evidence=(), reason="The learner did not say it.")


def _combine(criterion: Criterion, seen: _Partial, heard: _Partial) -> _Partial:
    outcomes = {seen.outcome, heard.outcome}
    conflict = outcomes == {Outcome.PERFORMED, Outcome.NOT_PERFORMED}
    if criterion.combine is CombineRule.ALL:
        if outcomes == {Outcome.PERFORMED}:
            outcome = Outcome.PERFORMED
        elif Outcome.NOT_PERFORMED in outcomes:
            outcome = Outcome.NOT_PERFORMED
        else:
            outcome = Outcome.NOT_ASSESSABLE
        # A conflict decides the outcome here: the part not shown may have been missed.
        uncertain = seen.uncertain or heard.uncertain or conflict
    else:
        if Outcome.PERFORMED in outcomes:
            outcome = Outcome.PERFORMED
        elif outcomes == {Outcome.NOT_PERFORMED}:
            outcome = Outcome.NOT_PERFORMED
        else:
            outcome = Outcome.NOT_ASSESSABLE
        # Either one is enough, so one that shows it surely is enough to be sure, whatever the other shows.
        showing = [part for part in (seen, heard) if part.outcome is Outcome.PERFORMED]
        uncertain = all(part.uncertain for part in showing) if showing else (seen.uncertain or heard.uncertain)
    flags = [*seen.flags, *heard.flags]
    if conflict:
        flags.append("seen_heard_conflict")
    evidence = (
        [*seen.evidence, *heard.evidence]
        if outcome is Outcome.PERFORMED
        else [
            *(seen.evidence if seen.outcome is outcome else ()),
            *(heard.evidence if heard.outcome is outcome else ()),
        ]
    )
    reason = f"Seen: {seen.reason} Heard: {heard.reason}"
    if seen.outcome is not heard.outcome:
        reason += " " + _COMBINE_RULE[criterion.combine]
    return _Partial(outcome, uncertain=uncertain, flags=tuple(flags), evidence=_merge(list(evidence)), reason=reason, runs=seen.runs, view=seen.view)


def _done_lead(*, done: bool | None, explained: bool | None) -> str:
    """The plain summary a reason starts with, for an item that is done and may be explained."""
    if done is True:
        return "Done and explained." if explained else "Done."
    if explained:
        return "Explained, but not seen done: explaining an action is not doing it." if done is False else "Explained, but the video did not show whether it was done."
    return "Not done." if done is False else "Could not be seen."


def _doing(criterion: Criterion, data: FusionInputs) -> tuple[_Partial, bool | None, bool | None]:
    """Seen decides; an explanation is reported, never credited as doing it."""
    seen = _seen(criterion, data)
    said = _heard(criterion, data, in_step=False) if data.utterances and data.speech_matches is not None else None
    done, explained = _ANSWER[seen.outcome], None if said is None else _ANSWER[said.outcome]
    flags, evidence = list(seen.flags), list(seen.evidence)
    reason = f"{_done_lead(done=done, explained=explained)} Seen: {seen.reason}"
    if explained and said is not None:
        reason += f" Heard: {said.reason}"
        if done is not True:
            flags.append("explained_not_done" if done is False else "explained_not_seen")
            evidence.extend(said.evidence)  # where they explained it; the outcome still rests on what was seen
    partial = _Partial(seen.outcome, uncertain=seen.uncertain, flags=tuple(flags), evidence=_merge(evidence), reason=reason, runs=seen.runs, view=seen.view)
    return partial, done, explained


def _explaining(criterion: Criterion, data: FusionInputs) -> tuple[_Partial, bool | None, bool | None]:
    """A mannequin cannot show it: explaining it is enough, and so is visibly doing it."""
    seen, heard = _seen(criterion, data), _heard(criterion, data, in_step=False)
    done, explained = _ANSWER[seen.outcome], _ANSWER[heard.outcome]
    showing = [part for part in (seen, heard) if part.outcome is Outcome.PERFORMED]
    if showing:
        outcome, uncertain = Outcome.PERFORMED, all(part.uncertain for part in showing)
        lead = "Done and explained." if done and explained else "Done." if done else "Explained: a mannequin cannot show this, so explaining it counts."
    elif heard.outcome is Outcome.NOT_PERFORMED:
        # The camera not showing it is expected on a mannequin, so only the explanation decides.
        outcome, uncertain, lead = Outcome.NOT_PERFORMED, heard.uncertain, "Not explained."
    else:
        outcome, uncertain, lead = Outcome.NOT_ASSESSABLE, True, "Whether it was explained could not be checked."
    flags = [*heard.flags, *(seen.flags if done else ())]
    reason = f"{lead} Heard: {heard.reason}" + (f" Seen: {seen.reason}" if done else "")
    evidence = [item for part in showing for item in part.evidence]
    # The camera not seeing it is expected here, so how well it could be seen matters only when it was seen done.
    view = seen.view if done else None
    return _Partial(outcome, uncertain=uncertain, flags=tuple(flags), evidence=_merge(evidence), reason=reason, runs=seen.runs, view=view), done, explained


def _doing_and_explaining(criterion: Criterion, data: FusionInputs) -> tuple[_Partial, bool | None, bool | None]:
    """Both are needed: the action, seen, and the part a mannequin cannot show, explained."""
    seen, heard = _seen(criterion, data), _heard(criterion, data, in_step=False)
    done, explained = _ANSWER[seen.outcome], _ANSWER[heard.outcome]
    outcomes = {seen.outcome, heard.outcome}
    if outcomes == {Outcome.PERFORMED}:
        outcome = Outcome.PERFORMED
    elif Outcome.NOT_PERFORMED in outcomes:
        outcome = Outcome.NOT_PERFORMED
    else:
        outcome = Outcome.NOT_ASSESSABLE
    # Unlike the "all" rule, a missing explanation is not a conflict: the transcript shows it was not given.
    uncertain = seen.uncertain or heard.uncertain or outcome is Outcome.NOT_ASSESSABLE
    flags = [*seen.flags, *heard.flags]
    if done and explained is False:
        flags.append("done_not_explained")
        lead = "Done, but not explained: this item also needs the part a mannequin cannot show explained."
    elif explained and done is not True:
        flags.append("explained_not_done" if done is False else "explained_not_seen")
        lead = _done_lead(done=done, explained=explained)
    elif explained is False:
        lead = "Not done or explained." if done is False else "Not explained, and the video did not show whether it was done."
    elif explained is None:
        lead = f"{_done_lead(done=done, explained=None)} Whether it was explained could not be checked."
    else:
        lead = "Done and explained."
    reason = f"{lead} Seen: {seen.reason} Heard: {heard.reason}"
    partial = _Partial(outcome, uncertain=uncertain, flags=tuple(flags), evidence=_merge([*seen.evidence, *heard.evidence]), reason=reason, runs=seen.runs, view=seen.view)
    return partial, done, explained


def _skill_lab(criterion: Criterion, data: FusionInputs) -> tuple[_Partial, bool | None, bool | None]:
    """An item of a checklist rubric: the partial outcome, whether it was seen done and whether it was explained."""
    if criterion.shown_by is ShownBy.DOING:
        return _doing(criterion, data)
    if criterion.shown_by is ShownBy.EXPLAINING:
        return _explaining(criterion, data)
    if criterion.shown_by is ShownBy.DOING_AND_EXPLAINING:
        return _doing_and_explaining(criterion, data)
    heard = _heard(criterion, data)  # saying: the words are the action, held to the step's time like any spoken step
    return heard, None, _ANSWER[heard.outcome]


def _in_range(value: float, low: float | None, high: float | None) -> bool:
    return (low is None or value >= low) and (high is None or value <= high)


def _range_text(low: float | None, high: float | None) -> str:
    if low is not None and high is not None:
        return f"{low:g}-{high:g}"
    return f"at least {low:g}" if low is not None else f"at most {high:g}"


def _compression_source(data: FusionInputs) -> CompressionAnalysis | None:
    if data.qcpr and data.qcpr.compressions.compression_count:
        return data.qcpr.compressions
    if data.compressions and data.compressions.has_compressions:
        return data.compressions
    return None


def _no_compressions(criterion: Criterion, data: FusionInputs) -> _Partial:
    step = data.steps.get(criterion.step_key) if data.steps else None
    if step and step.status == STEP_ABSENT:
        return _Partial(Outcome.NOT_PERFORMED, uncertain=True, flags=("step_absent",), evidence=(), reason="No compressions were found in the attempt.")
    return _Partial(Outcome.NOT_ASSESSABLE, uncertain=True, flags=("not_measured",), evidence=(), reason="Compressions could not be measured from this recording.")


def _active_evidence(analysis: CompressionAnalysis, note: str) -> list[Evidence]:
    return [Evidence(interval.start_s, interval.end_s, "measured", note) for interval in analysis.active_intervals]


def _measured(criterion: Criterion, data: FusionInputs) -> _Partial:
    measure = criterion.measure
    if measure is None:  # guarded by the rubric validator
        return _Partial(Outcome.NOT_ASSESSABLE, uncertain=False, flags=(), evidence=(), reason="No measure defined.")
    signal = measure.signal

    if signal in {MeasureSignal.COMPRESSION_RATE, MeasureSignal.COMPRESSION_PAUSE}:
        analysis = _compression_source(data)
        if analysis is None:
            return _no_compressions(criterion, data)
        if signal is MeasureSignal.COMPRESSION_RATE:
            low, high = measure.min, measure.max
            share = analysis.share_in_range(low if low is not None else 0.0, high if high is not None else float("inf")) or 0.0
            needed = measure.min_share if measure.min_share is not None else DEFAULT_MIN_SHARE
            median = analysis.median_rate_cpm or 0.0
            note = f"median {median:.0f}/min; {share:.0%} of the time within {_range_text(low, high)}/min ({analysis.source})"
            outcome = Outcome.PERFORMED if share >= needed else Outcome.NOT_PERFORMED
            return _Partial(outcome, uncertain=False, flags=(), evidence=_merge(_active_evidence(analysis, note)), reason=note[0].upper() + note[1:] + ".")
        longest = analysis.max_pause_s or 0.0
        note = f"longest pause {longest:.1f} s ({analysis.source})"
        outcome = Outcome.PERFORMED if _in_range(longest, measure.min, measure.max) else Outcome.NOT_PERFORMED
        evidence = [Evidence(p.start_s, p.end_s, "measured", f"pause {p.duration_s:.1f} s") for p in analysis.pauses] or _active_evidence(analysis, note)
        return _Partial(outcome, uncertain=False, flags=(), evidence=_merge(evidence), reason=note[0].upper() + note[1:] + ".")

    if signal in {MeasureSignal.COMPRESSION_DEPTH, MeasureSignal.COMPRESSION_RECOIL}:
        qcpr = data.qcpr
        if qcpr is None:
            return _Partial(Outcome.NOT_ASSESSABLE, uncertain=False, flags=("needs_qcpr",), evidence=(), reason="Needs the mannequin's sensor data.")
        if signal is MeasureSignal.COMPRESSION_DEPTH:
            share = qcpr.depth_share_in_range(measure.min if measure.min is not None else 0.0, measure.max if measure.max is not None else float("inf"))
            if share is None:
                return _Partial(Outcome.NOT_ASSESSABLE, uncertain=False, flags=("needs_qcpr",), evidence=(), reason="The sensor data has no depth.")
            needed = measure.min_share if measure.min_share is not None else DEFAULT_MIN_SHARE
            note = f"{share:.0%} of compressions {_range_text(measure.min, measure.max)} mm deep (median {qcpr.median_depth_mm or 0:.0f} mm)"
        else:
            share = qcpr.full_recoil_share
            if share is None:
                return _Partial(Outcome.NOT_ASSESSABLE, uncertain=False, flags=("needs_qcpr",), evidence=(), reason="The sensor data has no recoil.")
            needed = measure.min_share if measure.min_share is not None else DEFAULT_RECOIL_SHARE
            note = f"full recoil on {share:.0%} of compressions"
        outcome = Outcome.PERFORMED if share >= needed else Outcome.NOT_PERFORMED
        return _Partial(outcome, uncertain=False, flags=(), evidence=_merge(_active_evidence(qcpr.compressions, note)), reason=note[0].upper() + note[1:] + ".")

    if signal is MeasureSignal.STEP_DURATION:
        step = data.steps.get(criterion.step_key) if data.steps else None
        if step is None or step.status != STEP_FOUND or step.start_s is None or step.end_s is None:
            return _Partial(Outcome.NOT_ASSESSABLE, uncertain=True, flags=("step_not_timed",), evidence=(), reason="The step could not be timed.")
        duration = step.end_s - step.start_s
        outcome = Outcome.PERFORMED if _in_range(duration, measure.min, measure.max) else Outcome.NOT_PERFORMED
        near = any(bound is not None and abs(duration - bound) <= STEP_BOUNDARY_TOLERANCE_S for bound in (measure.min, measure.max))
        flags = ("near_threshold",) if near else ()
        note = f"took {duration:.1f} s"
        return _Partial(outcome, uncertain=near, flags=flags, evidence=(Evidence(step.start_s, step.end_s, "measured", note),), reason=f"The step {note}.")

    # Zone exits from the capture mat.
    if data.zone_exits is None or measure.zone not in data.zone_exits:
        return _Partial(Outcome.NOT_ASSESSABLE, uncertain=False, flags=("zones_unavailable",), evidence=(), reason="Mat zones were not tracked for this recording.")
    exits = data.zone_exits[measure.zone or ""]
    outcome = Outcome.PERFORMED if _in_range(exits, measure.min, measure.max if measure.max is not None else 0) else Outcome.NOT_PERFORMED
    step = data.steps.get(criterion.step_key) if data.steps else None
    evidence = (Evidence(step.start_s, step.end_s, "measured", f"{exits} exits"),) if step and step.start_s is not None and step.end_s is not None else ()
    return _Partial(outcome, uncertain=False, flags=(), evidence=evidence, reason=f"Hands left the {measure.zone} zone {exits} times.")


def fuse_criterion(criterion: Criterion, data: FusionInputs) -> CriterionFinding:
    """Apply the rules for one criterion."""
    done: bool | None = None
    explained: bool | None = None
    if criterion.shown_by is not None:
        partial, done, explained = _skill_lab(criterion, data)
    elif criterion.evidence is EvidenceType.SEEN:
        partial = _seen(criterion, data)
    elif criterion.evidence is EvidenceType.HEARD:
        partial = _heard(criterion, data)
    elif criterion.evidence is EvidenceType.BOTH:
        partial = _combine(criterion, _seen(criterion, data), _heard(criterion, data))
    else:
        partial = _measured(criterion, data)

    outcome, flags, uncertain, reason = partial.outcome, list(partial.flags), partial.uncertain, partial.reason
    # A zero-length interval (as serialised, to 0.01 s) is no clip, so it is no evidence either.
    evidence = tuple(e for e in partial.evidence if round(e.end_s, 2) > round(e.start_s, 2))
    if outcome is Outcome.PERFORMED and not evidence:
        outcome = Outcome.NOT_ASSESSABLE
        flags.append("no_evidence_interval")
        uncertain = True
        reason = f"Not credited: no moment in the recording could be pointed at. {reason}"
        # What showed it has nothing to point at, so it can no longer be said to have been done or explained.
        done = None if done else done
        explained = None if explained else explained
    if criterion.critical and outcome is Outcome.NOT_PERFORMED:
        flags.append("critical_not_performed")
    finding = CriterionFinding(
        criterion_key=criterion.key,
        outcome=outcome,
        uncertain=uncertain,
        flags=tuple(dict.fromkeys(flags)),
        evidence=evidence,
        runs=partial.runs,
        reason=reason,
        shown_by=criterion.shown_by,
        done=done,
        explained=explained,
        view=partial.view,
    )
    return replace(finding, check=evidence_check(criterion, finding))


# ---- The questions faculty ask of every judgement -------------------------------------------------------------------

# Evidence pointing two ways.
_CONTRADICTIONS = {
    "seen_heard_conflict": "What was seen and what was heard point different ways.",
    "explained_not_done": "The student explained it, but the video shows it was not done.",
}
# Why the evidence may not be enough for the outcome.
_GAPS = {
    "no_evidence_interval": "No moment in the video could be pointed at.",
    "vision_unavailable": "The video was not analysed.",
    "step_not_visible": "The camera did not show this step.",
    "step_absent": "The step was not found, and the video was not looked through again to confirm it was missing.",
    "not_inspected": "The step was found but not looked at closely.",
    "speech_unavailable": "The sound was not transcribed.",
    "no_speech": "No speech was heard in the recording.",
    "speech_matching_unavailable": "What was said could not be matched to this item.",
    "outside_step_window": "It was said outside the time of this step.",
    "speaker_unattributed": "It is not certain the student was the one who said it.",
    "said_by_other_speaker": "Only someone other than the student said it.",
    "explained_not_seen": "The student explained it, but the video does not show whether it was done.",
    "not_measured": "It could not be measured from this recording.",
    "needs_qcpr": "It needs the mannequin's sensor data.",
    "step_not_timed": "The step could not be timed.",
    "near_threshold": "The measurement is close to the limit.",
    "zones_unavailable": "The mat zones were not tracked.",
}
_VIEW_GAPS = {VIEW_PARTIAL: "Part of the action was out of view.", VIEW_NONE: "The action was not in view."}


def _runs_disagree(runs: tuple[str, ...]) -> str:
    counts = Counter(runs)
    found = [f"{counts[outcome.value]} {words}" for outcome, words in _RUN_FOUND.items() if counts[outcome.value]]
    return f"The {len(runs)} separate looks at this step did not agree: {', '.join(found)}."


def _observed(evidence: tuple[Evidence, ...]) -> str:
    """What exactly was observed: what was seen, the words said and what was measured, in time order."""
    parts: list[str] = []
    for item in sorted(evidence, key=lambda e: e.start_s):
        note = item.note.strip()
        if not note:
            continue
        if item.modality == "heard":
            gloss = f" ({item.english})" if item.english and normalise_text(item.english) != normalise_text(note) else ""
            text = f'Said: "{note}"{gloss}.'
        else:
            text = note if note.endswith((".", "!", "?")) else f"{note[0].upper()}{note[1:]}."
        if text not in parts:
            parts.append(text)
    return " ".join(parts)


def evidence_check(criterion: Criterion, finding: CriterionFinding, order: OrderCheck | None = None) -> EvidenceCheck:
    """Answer faculty's questions about one finding from its outcome, flags, evidence and view, by rule.

    The evidence is enough only when the outcome is decided, nothing about it is uncertain, nothing contradicts it and
    the action, where it had to be seen, was in full view. A critical item, evidence that is not enough, contradicting
    evidence, or an item done out of order each need a faculty member to look.
    """
    flags = set(finding.flags)
    open_question = finding.uncertain or finding.outcome is Outcome.NOT_ASSESSABLE
    contradictions: list[str] = []
    if "runs_disagree" in flags and finding.runs:
        contradictions.append(_runs_disagree(finding.runs))
    if "step_rechecked" in flags and finding.outcome is Outcome.PERFORMED:
        contradictions.append("A first look through the whole video did not find this step; a closer look did.")
    for flag, text in _CONTRADICTIONS.items():
        # Under "either is enough", seen and heard differing is not a contradiction once one of them showed it surely.
        if flag in flags and (flag != "seen_heard_conflict" or criterion.combine is CombineRule.ALL or open_question):
            contradictions.append(text)
    gaps = [text for flag, text in _GAPS.items() if flag in flags] if open_question else []
    if finding.view in _VIEW_GAPS:
        gaps.append(_VIEW_GAPS[finding.view])
    if open_question and not gaps and not contradictions:
        gaps.append("There was not enough to decide." if finding.outcome is Outcome.NOT_ASSESSABLE else "The evidence is not clear-cut.")
    sufficient = not open_question and not gaps and not contradictions
    reasons: list[str] = []
    if criterion.critical:
        reasons.append("Critical step: confirm the outcome yourself.")
    if contradictions:
        reasons.append("Some of the evidence points the other way.")
    if not sufficient and gaps:
        reasons.append("The evidence is not enough to be sure.")
    if order is not None and order.status == ORDER_OUT_OF_ORDER:
        reasons.append("Done out of order.")
    return EvidenceCheck(
        observed=_observed(finding.evidence),
        view=finding.view,
        contradictions=tuple(contradictions),
        gaps=tuple(dict.fromkeys(gaps)),
        sufficient=sufficient,
        needs_faculty=bool(reasons),
        faculty_reasons=tuple(reasons),
    )


# ---- Order ----------------------------------------------------------------------------------------------------------


def _clock(seconds: float) -> str:
    minutes, rest = divmod(round(max(0.0, seconds)), 60)
    return f"{minutes:02d}:{rest:02d}"


def _done_at(criterion: Criterion, finding: CriterionFinding) -> float | None:
    """When the item was first done, or None when it was not seen done (or, explained, has no place in the order)."""
    if criterion.shown_by is ShownBy.EXPLAINING:
        return None
    if criterion.shown_by in {ShownBy.DOING, ShownBy.DOING_AND_EXPLAINING}:
        if finding.done is not True:
            return None
        times = [item.start_s for item in finding.evidence if item.modality == "seen"]
    else:
        if finding.outcome is not Outcome.PERFORMED:
            return None
        times = [item.start_s for item in finding.evidence]
    return min(times) if times else None


def order_check(criterion: Criterion, findings: dict[str, CriterionFinding], rubric: Rubric) -> OrderCheck | None:
    """Whether ``criterion`` was done after every item the rubric puts before it; None when no order applies to it."""
    before = [rubric.criterion(key) for key in criterion.after if key in findings]
    before = [item for item in before if item.shown_by is not ShownBy.EXPLAINING]
    if not before or criterion.shown_by is ShownBy.EXPLAINING:
        return None
    at = _done_at(criterion, findings[criterion.key])
    if at is None:
        return OrderCheck(ORDER_UNKNOWN, "The order could not be checked: this was not seen done.")
    times = {item.key: _done_at(item, findings[item.key]) for item in before}
    early = [item for item in before if times[item.key] is not None and at + ORDER_TOLERANCE_S < times[item.key]]  # type: ignore[operator]
    if early:
        named = ", ".join(f'"{item.title}" ({_clock(times[item.key] or 0.0)})' for item in early)
        return OrderCheck(ORDER_OUT_OF_ORDER, f"Done at {_clock(at)}, before {named}, which should come first.", tuple(item.key for item in early))
    missing = [item for item in before if times[item.key] is None]
    if missing:
        named = ", ".join(f'"{item.title}"' for item in missing)
        return OrderCheck(ORDER_UNKNOWN, f"The order could not be checked: {named} was not seen done.")
    named = ", ".join(f'"{item.title}"' for item in before)
    return OrderCheck(ORDER_IN_ORDER, f"Done after {named}, as it should be.")


def fuse(data: FusionInputs) -> list[CriterionFinding]:
    """Fused findings for every criterion, in rubric order, with the order rules applied."""
    findings = [fuse_criterion(criterion, data) for criterion in data.rubric.criteria]
    by_key = {finding.criterion_key: finding for finding in findings}
    ordered: list[CriterionFinding] = []
    for criterion, finding in zip(data.rubric.criteria, findings):
        order = order_check(criterion, by_key, data.rubric) if criterion.after else None
        if order is None:
            ordered.append(finding)
            continue
        flags = (*finding.flags, "out_of_order") if order.status == ORDER_OUT_OF_ORDER else finding.flags
        with_order = replace(finding, order=order, flags=flags)
        ordered.append(replace(with_order, check=evidence_check(criterion, with_order, order)))
    return ordered
