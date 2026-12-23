"""Feedback drafts for faculty: a tip for each item a student missed or that could not be checked, and a summary.

After reviewing an attempt, faculty send the student feedback. This module drafts it from the rubric and the findings
only. Faculty edit the draft before the student reads it, so nothing here reaches a learner directly. The feedback in
``result.json`` (``feedback.py``) is unchanged: it is still made of the rubric's faculty-written lines.

- An item's final outcome is faculty's when they gave one, otherwise the AI's. Items whose final outcome is "not
  performed" or "not assessable" get a tip, critical ones first, then in rubric order; no other item does.
- What the AI found (its reason, and whether it saw the action done or heard it explained) goes to the language model
  only when faculty kept its outcome: an outcome faculty changed is written about from the rubric alone. The sentences
  of a reason about how the attempt was checked ("2 of 3 inspections: performed.") are left out.
- The language model writes the tips and the summary (prompt ``feedback-draft/v1``). Code keeps a tip only for an item
  that asked for one, and only when it keeps to the brief: not much longer than asked, nothing about how the attempt
  was checked (AI, models, runs, confidence, the video analysis), and no number that the rubric, the findings and the
  context do not have. The rules write any other tip, and a summary that breaks the same rules.
- The rules write the whole draft when there is no language model or nothing has an outcome, and when the call fails,
  takes too long or answers nothing usable: each tip is the rubric's feedback line for the outcome and what good looks
  like, and the summary is a template from the counts and the critical items to improve. Faculty edit the draft
  anyway, so a model outage never fails the request.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from loguru import logger
from pydantic import BaseModel

from skillvideo_ai import prompts
from skillvideo_ai.rubric import Outcome, ShownBy

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence

    from skillvideo_ai.adapters import LanguageModel, UsageRecord
    from skillvideo_ai.models import FeedbackContext, FeedbackFinding
    from skillvideo_ai.rubric import Criterion, Rubric

FEEDBACK_DRAFT_STAGE = "feedback_draft"
FEEDBACK_DRAFT_TIMEOUT_S = 90.0  # after that the rules write the draft, so the caller gets an answer in time
MAX_TIP_WORDS = 70  # the prompt asks for at most 45; a tip much longer than that did not keep to the brief
MAX_SUMMARY_WORDS = 120  # the prompt asks for 2 to 4 sentences
MAX_REASON_CHARS = 600
MAX_PHRASES = 6
MAX_CRITICAL_NAMED = 3
GOOD_PRACTICE = " What good looks like: "

_SPACES = re.compile(r"\s+")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
_DIGITS = re.compile(r"\d+(?:\.\d+)?")
_WORDS = re.compile(r"[a-z]+")
# Numbers a rubric may spell out ("two rescue breaths"), which a tip may write in digits.
_NUMBER_WORDS = {word: number for number, word in enumerate(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"))}
_NUMBER_WORDS.update(thirteen=13, fourteen=14, fifteen=15, sixteen=16, seventeen=17, eighteen=18, nineteen=19, twenty=20, thirty=30, forty=40, fifty=50, sixty=60, hundred=100)
# How the attempt was checked, which a draft never mentions (it is about what the student did) and the model is not shown.
_MACHINERY = re.compile(
    r"(?-i:\bA\.?I\b)|\bartificial intelligence\b|\bmachine learning\b|\b(?:language|vision|speech|AI|ML) models?\b|\bvision pass(?:es)?\b"
    r"|\bvideo analysis\b|\banaly[sz]is of (?:the|your) (?:video|recording)\b|\bconfidence (?:score|level|rating)s?\b|\b(?:low|high|limited) confidence\b"
    r"|\b(?:model|inspection) runs?\b|\b\d+ of \d+ (?:runs|inspections)\b|\bthe inspections\b|\bautomated (?:review|assessment|analysis|check)s?\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ItemResult:
    """One rubric item with a final outcome, and what the AI found about it.

    ``observed`` (the AI's reason, without its sentences about how the attempt was checked), ``done`` and ``explained``
    are the AI's, kept only when faculty did not change its outcome.
    """

    criterion: Criterion
    position: int  # in rubric order
    outcome: Outcome  # faculty's when they gave one, otherwise the AI's
    changed_by_faculty: bool = False  # faculty gave an outcome other than the AI's
    shown_by: ShownBy | None = None
    observed: str | None = None
    done: bool | None = None
    explained: bool | None = None

    @property
    def needs_tip(self) -> bool:
        """Missed, or could not be checked: the student gets a tip on it."""
        return self.outcome is not Outcome.PERFORMED


@dataclass(frozen=True)
class Tip:
    """One item's tip, for faculty to edit."""

    criterion_key: str
    text: str


@dataclass(frozen=True)
class FeedbackDraft:
    """The draft: a summary, and one tip per item to improve, most important first."""

    summary: str
    tips: tuple[Tip, ...]
    generated_by: Literal["model", "rules"]
    model: str | None = None  # the language model that wrote it; None when the rules did
    prompt_version: str = prompts.FEEDBACK_DRAFT_VERSION


# --- What the language model returns --------------------------------------------------------


class TipAnswer(BaseModel):
    criterionKey: str
    text: str


class FeedbackDraftAnswer(BaseModel):
    summary: str
    tips: list[TipAnswer]


# --- Which items get a tip --------------------------------------------------------------------


def _plain(text: str) -> str:
    """``text`` on one line."""
    return _SPACES.sub(" ", text).strip()


def _clip(text: str, limit: int) -> str:
    """``text`` on one line, shortened at a word boundary."""
    line = _plain(text)
    return line if len(line) <= limit else line[:limit].rsplit(" ", 1)[0] + "…"


def _observation(reason: str | None) -> str | None:
    """The AI's reason without its sentences about how the attempt was checked, such as "3 of 3 inspections: performed."."""
    kept = [sentence for sentence in _SENTENCE_BREAK.split(_plain(reason or "")) if sentence and _MACHINERY.search(sentence) is None]
    return _clip(" ".join(kept), MAX_REASON_CHARS) or None


def item_results(rubric: Rubric, findings: Iterable[FeedbackFinding], outcomes: Mapping[str, Outcome]) -> list[ItemResult]:
    """Every rubric item that has a final outcome, in rubric order.

    The final outcome is faculty's when they gave one, otherwise the AI's; an item with neither is left out. Findings
    and outcomes for keys the rubric does not have are ignored, and so is a second finding for the same key.
    """
    found: dict[str, FeedbackFinding] = {}
    for finding in findings:
        found.setdefault(finding.criterion_key, finding)
    results: list[ItemResult] = []
    for position, criterion in enumerate(rubric.criteria):
        finding = found.get(criterion.key)
        decided = Outcome(outcomes[criterion.key]) if criterion.key in outcomes else None
        if finding is None:
            if decided is not None:
                results.append(ItemResult(criterion, position, decided, shown_by=criterion.shown_by))
            continue
        shown_by = criterion.shown_by or finding.shown_by
        if decided is not None and decided is not finding.outcome:
            # What the AI saw led to an outcome faculty did not accept, so none of it is used.
            results.append(ItemResult(criterion, position, decided, changed_by_faculty=True, shown_by=shown_by))
            continue
        observed = _observation(finding.reason)
        results.append(ItemResult(criterion, position, finding.outcome, shown_by=shown_by, observed=observed, done=finding.done, explained=finding.explained))
    return results


def _importance(result: ItemResult) -> tuple[bool, int]:
    return not result.criterion.critical, result.position


def items_to_improve(results: Iterable[ItemResult]) -> list[ItemResult]:
    """Items missed or not checkable, which get a tip: critical ones first, then in rubric order."""
    return sorted((result for result in results if result.needs_tip), key=_importance)


def items_done_well(results: Iterable[ItemResult]) -> list[ItemResult]:
    """Items the student did: critical ones first, then in rubric order."""
    return sorted((result for result in results if not result.needs_tip), key=_importance)


# --- What the prompt shows --------------------------------------------------------------------


def tip_input(rubric: Rubric, result: ItemResult) -> dict[str, object]:
    """What the prompt shows for one item to improve: the item, its outcome, what the AI found and what the rubric asks.

    What the AI found (its reason, and whether it saw the action done or heard it explained) is left out when faculty
    changed the outcome, so the tip is written from the rubric alone. An item shown by explaining is described only by
    what must be explained: a mannequin cannot show it.
    """
    criterion = result.criterion
    data: dict[str, object] = {"criterionKey": criterion.key, "title": criterion.title, "critical": criterion.critical, "step": rubric.step(criterion.step_key).title}
    if result.shown_by is not None:
        data["shownBy"] = result.shown_by.value
    data.update(outcome=result.outcome.value, changedByFaculty=result.changed_by_faculty)
    if not result.changed_by_faculty:
        if result.observed:
            data["observed"] = result.observed
        if result.shown_by is not None:
            data.update(done=result.done, explained=result.explained)
    if criterion.visual is not None and result.shown_by is not ShownBy.EXPLAINING:
        data.update(question=criterion.visual.question, performedWhen=criterion.visual.performed_when)
    if criterion.spoken is not None:
        data.update(say=criterion.spoken.description, phrases=criterion.spoken.phrases[:MAX_PHRASES])
    data["feedbackLine"] = criterion.feedback.for_outcome(result.outcome)
    return data


def _done_well_input(result: ItemResult) -> dict[str, object]:
    return {"title": result.criterion.title, "critical": result.criterion.critical}


# --- The rules --------------------------------------------------------------------------------


def _sentence(text: str) -> str:
    """``text`` on one line, ending as a sentence does."""
    line = _plain(text)
    return line if not line or line[-1] in ".!?" else f"{line}."


def good_practice(criterion: Criterion) -> str:
    """The rubric's best description of the item done right.

    What must be seen and what must be said, as the item checks them (for an item shown by explaining, only what must
    be explained: a mannequin cannot show it), or, for a measured item, its title, which states the target.
    """
    seen = criterion.visual.performed_when if criterion.visual is not None else ""
    said = criterion.spoken.description if criterion.spoken is not None else ""
    parts = [said] if criterion.shown_by is ShownBy.EXPLAINING else [seen, said]
    return " ".join(_sentence(part) for part in parts if part.strip()) or _sentence(criterion.title)


def rules_tip(result: ItemResult) -> str:
    """The rubric's feedback line for the outcome, then what good looks like."""
    criterion = result.criterion
    return f"{_sentence(criterion.feedback.for_outcome(result.outcome))}{GOOD_PRACTICE}{good_practice(criterion)}"


def _items(count: int) -> str:
    return f"{count} item" if count == 1 else f"{count} items"


def rules_summary(results: Sequence[ItemResult]) -> str:
    """A short summary from the counts and the titles of the critical items to improve."""
    if not results:
        return "No checklist item has an outcome yet, so there is no feedback to give."
    shown = sum(result.outcome is Outcome.PERFORMED for result in results)
    missed = sum(result.outcome is Outcome.NOT_PERFORMED for result in results)
    unchecked = len(results) - shown - missed
    if shown == len(results):
        everything = "the one checklist item" if shown == 1 else f"all {shown} checklist items"
        return f"You showed {everything}. Keep up this standard."
    sentences = [f"You showed {shown} of the {len(results)} checklist items." if shown else "None of the checklist items was shown this time."]
    critical = [result.criterion.title.rstrip(".") for result in items_to_improve(results) if result.criterion.critical]
    if critical:
        named = "; ".join(critical[:MAX_CRITICAL_NAMED])
        if len(critical) > MAX_CRITICAL_NAMED:
            named += f" and {len(critical) - MAX_CRITICAL_NAMED} more"
        sentences.append(f"Start with the critical {'item' if len(critical) == 1 else 'items'}: {named}.")
    left = [f"{_items(missed)} {'was' if missed == 1 else 'were'} not shown"] if missed else []
    if unchecked:
        left.append(f"{_items(unchecked)} could not be checked in the recording")
    sentences.append(f"{' and '.join(left)}. Each tip says how to get it right next time.")
    return " ".join(sentences)


def rules_draft(results: Sequence[ItemResult]) -> FeedbackDraft:
    """The whole draft from the rubric's own lines: the same results always give the same draft."""
    tips = tuple(Tip(result.criterion.key, rules_tip(result)) for result in items_to_improve(results))
    return FeedbackDraft(rules_summary(results), tips, "rules")


# --- Checking and merging the model's answer --------------------------------------------------


def _numbers(text: str, *, words: bool = False) -> set[float]:
    """The numbers written in digits in ``text`` and, with ``words``, those written as words ("two")."""
    found = {float(token) for token in _DIGITS.findall(text)}
    if words:
        found.update(_NUMBER_WORDS[word] for word in _WORDS.findall(text.lower()) if word in _NUMBER_WORDS)
    return found


def grounded_numbers(rubric: Rubric, results: Sequence[ItemResult], context: FeedbackContext | None) -> set[float]:
    """The numbers a draft may use: those in the rubric's text, the findings' reasons and the context, and the counts."""
    texts = [rubric.title, rubric.scenario or "", *rubric.competency_codes]
    for step in rubric.steps:
        texts += [step.title, step.description]
    for criterion in rubric.criteria:
        texts += [criterion.title, criterion.feedback.performed, criterion.feedback.not_performed, criterion.feedback.not_assessable]
        if criterion.visual is not None:
            texts += [criterion.visual.question, criterion.visual.performed_when]
        if criterion.spoken is not None:
            texts += [criterion.spoken.description, *criterion.spoken.phrases]
    texts += [result.observed or "" for result in results]
    if context is not None:
        texts += [context.session_title or "", *context.competencies]
    numbers: set[float] = set().union(*(_numbers(text, words=True) for text in texts))
    shown = sum(result.outcome is Outcome.PERFORMED for result in results)
    missed = sum(result.outcome is Outcome.NOT_PERFORMED for result in results)
    numbers.update(float(count) for count in (len(results), shown, missed, len(results) - shown - missed, len(results) - shown))
    return numbers


def within_brief(text: str, max_words: int, numbers: set[float]) -> bool:
    """Whether text the model wrote may go into the draft.

    It must not be empty or much longer than asked, must not mention how the attempt was checked (AI, models, runs,
    confidence, the video analysis), and every number in it must be one the rubric, the findings or the context have.
    """
    return bool(text) and len(text.split()) <= max_words and _MACHINERY.search(text) is None and _numbers(text) <= numbers


def merge_answer(answer: FeedbackDraftAnswer, results: Sequence[ItemResult], numbers: set[float], model: str) -> FeedbackDraft:
    """The model's draft, with the rules standing in for each tip, and the summary, that is missing or off the brief.

    Tips for keys that were not asked for, and a second tip for the same key, are dropped. When nothing in the answer
    can be used, the rules write the whole draft.
    """
    wanted = items_to_improve(results)
    asked = {result.criterion.key for result in wanted}
    seen: set[str] = set()
    written: dict[str, str] = {}
    for tip in answer.tips:
        key = tip.criterionKey.strip()
        if key not in asked or key in seen:
            continue
        seen.add(key)
        text = _plain(tip.text)
        if within_brief(text, MAX_TIP_WORDS, numbers):
            written[key] = text
    summary = _plain(answer.summary)
    summary_usable = within_brief(summary, MAX_SUMMARY_WORDS, numbers)
    if not written and not summary_usable:
        logger.warning("[clinical-skills] Nothing in the model's feedback draft could be used; the rules wrote it")
        return rules_draft(results)
    filled = len(wanted) - len(written)
    if filled or not summary_usable:
        logger.info(f"[clinical-skills] Feedback draft: the rules wrote {filled} of {len(wanted)} tip(s){'' if summary_usable else ' and the summary'}")
    tips = tuple(Tip(result.criterion.key, written.get(result.criterion.key) or rules_tip(result)) for result in wanted)
    return FeedbackDraft(summary if summary_usable else rules_summary(results), tips, "model", model)


# --- The draft --------------------------------------------------------------------------------


async def draft_feedback(
    language: LanguageModel | None,
    rubric: Rubric,
    findings: Iterable[FeedbackFinding],
    outcomes: Mapping[str, Outcome],
    context: FeedbackContext | None,
    report: Callable[[UsageRecord], Awaitable[None]],
) -> FeedbackDraft:
    """The draft on one reviewed attempt; ``report`` receives the model call's usage.

    The rules write it when there is no language model or nothing has an outcome, and when the call fails, takes longer
    than ``FEEDBACK_DRAFT_TIMEOUT_S`` or answers nothing usable.
    """
    results = item_results(rubric, findings, outcomes)
    if language is None or not results:
        return rules_draft(results)
    prompt = prompts.feedback_draft_prompt(
        rubric,
        [tip_input(rubric, result) for result in items_to_improve(results)],
        [_done_well_input(result) for result in items_done_well(results)],
        session_title=context.session_title if context else None,
        competencies=context.competencies if context else (),
    )
    try:
        answer, usage = await asyncio.wait_for(
            language.complete_json(FEEDBACK_DRAFT_STAGE, prompts.FEEDBACK_DRAFT_SYSTEM, prompt, FeedbackDraftAnswer),
            timeout=FEEDBACK_DRAFT_TIMEOUT_S,
        )
    except Exception as error:  # faculty edit the draft anyway, so a model outage must not fail the request
        logger.warning(f"[clinical-skills] The model could not draft feedback on {rubric.reference}, so the rules did: {type(error).__name__}: {error}")
        return rules_draft(results)
    await report(usage)
    return merge_answer(answer, results, grounded_numbers(rubric, results, context), language.name)
