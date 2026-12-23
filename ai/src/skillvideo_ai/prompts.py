"""Versioned prompts for the vision and speech passes.

Every result stores the prompt versions it used. Change a prompt's text only
together with its version, because the faculty reference set must be re-run
on every prompt change before it goes live.

The prompts ask models to describe, never to grade: pass A finds when steps
happen, pass B says whether a specific action is visible, speech matching
says which transcript lines mean what a spoken check asks for (and who said
each line), and the rubric rules in code decide the outcome. The checklist
prompt turns a faculty checklist into rubric items and is versioned the same
way. The feedback-draft prompt writes improvement tips on a reviewed attempt
for faculty to edit, from the rubric and the findings only.

Students are assessed in a skill lab, on a mannequin that stands in for the
patient the checklist describes (often a child), with an examiner watching:
the prompts say so, with the rubric's scenario, so that what is done to the
mannequin counts as done to the patient and what is explained is not taken
for what is done.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from skillvideo_ai.rubric import ShownBy

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from skillvideo_ai.checklist import ChecklistPart, ContextSource
    from skillvideo_ai.competency import CompetencyItem
    from skillvideo_ai.fusion import Utterance
    from skillvideo_ai.rubric import Criterion, Rubric, Step

STEP_FINDING_VERSION = "step-finding/v4"
STEP_INSPECTION_VERSION = "step-inspection/v5"
STEP_RECHECK_VERSION = "step-recheck/v3"
TRANSCRIPTION_VERSION = "transcription/v4"
SPEECH_MATCHING_VERSION = "speech-matching/v3"
CHECKLIST_VERSION = "checklist/v6"
COMPETENCY_CHECK_VERSION = "competency-check/v1"
FEEDBACK_DRAFT_VERSION = "feedback-draft/v1"

OBSERVER_SYSTEM = (
    "You watch recordings of medical students practising a clinical skill on a training mannequin, a task trainer "
    "or a simulated patient. The mannequin stands in for the patient: what is done to it counts as done to the "
    "patient, and an action clearly acted out on it with the equipment counts as done. You report only what is "
    "visible in the video. You do not grade, praise or give advice. When the view does not let you tell, you say so "
    "instead of guessing."
)

TRANSCRIBER_SYSTEM = (
    "You transcribe recordings of medical students practising a clinical skill. You write down only words that are actually spoken, with their times. You never add, correct or summarise."
)

SPEECH_MATCHING_SYSTEM = (
    "You read timed transcripts of medical students practising a clinical skill, usually in a skill lab on a "
    "mannequin, with an examiner watching. You say who said each line, and for each check which lines of the "
    "transcript mean what the check asks for. You do not grade, praise or give advice, and you never point to a line "
    "that does not say it."
)

CHECKLIST_SYSTEM = (
    "You turn clinical skills checklists written by faculty (OSCE, DOAP or logbook checklists) into checks that an "
    "automated reviewer applies to a video recording, with sound, of a student performing the skill in a skill lab, "
    "on a mannequin. You keep the checklist's own items, order and meaning: you never add an item it does not "
    "contain, never drop one silently, and never narrow or widen what an item asks for."
)

FEEDBACK_DRAFT_SYSTEM = (
    "You help clinical faculty give feedback to medical students who practised a clinical skill in a skill lab, on a "
    "mannequin standing in for the patient, with an examiner watching. You write short, kind and specific tips from the "
    "checklist and the reviewed results only, and you never invent what the student did. A faculty member edits your "
    "draft before the student reads it."
)

COMPETENCY_CHECK_SYSTEM = (
    "You check curriculum mappings for a medical college. Faculty have linked each clinical skill to a competency code "
    "from the competency-based curriculum that applies to the students. Codes are renumbered between curriculum "
    "versions, so a code may name a different task in the version given. You compare the skill with the competency's "
    "own text only, and never suggest another code."
)

_SPEAKERS = {"learner": "learner", "other": "someone else"}


def clock(seconds: float) -> str:
    """``MM:SS.s``, the way Gemini reads media time (minutes may pass 59)."""
    minutes, rest = divmod(round(max(0.0, seconds), 1), 60)
    return f"{int(minutes):02d}:{rest:04.1f}"


def _scenario(rubric: Rubric) -> str:
    """The rubric's scenario as a sentence of its own, or nothing."""
    return f"The scenario: {rubric.scenario.strip().rstrip('.')}.\n" if rubric.scenario and rubric.scenario.strip() else ""


def step_finding_prompt(rubric: Rubric, duration_s: float) -> str:
    """Pass A: find when each step happens in the whole attempt, without sound."""
    steps = "\n".join(f"- stepKey={step.key}: {step.title}. {step.description}" for step in rubric.steps)
    return (
        f"This silent video shows one attempt at: {rubric.title}. It lasts {clock(duration_s)} (MM:SS.s).\n"
        f"{_scenario(rubric)}"
        "Find when each step below happens. Steps are listed in their usual order, but the learner may skip, "
        "repeat or reorder them.\n\n"
        f"{steps}\n\n"
        "Return one entry per stepKey:\n"
        "- status 'found' with start and end (MM:SS.s from the start of the video) for the first complete "
        "occurrence you can see;\n"
        "- status 'absent' if the video clearly shows the attempt and this step never happens;\n"
        "- status 'not_visible' if the step may happen but the camera does not show it.\n"
        f"Times must lie between 00:00.0 and {clock(duration_s)}. Keep the note to one short factual sentence."
    )


def _visual_questions(criteria: list[Criterion]) -> str:
    return "\n".join(
        f"- criterionKey={criterion.key}: {criterion.visual.question} Counts as performed when: {criterion.visual.performed_when}" for criterion in criteria if criterion.visual is not None
    )


_VIEW = (
    "For every criterionKey also give view, how well the action itself could be seen: 'clear' when all of it was in "
    "view; 'partial' when part of it was hidden, out of frame, blocked by a hand or body, or too small or blurred to be "
    "sure; 'hidden' when it was not in view."
)


def step_inspection_prompt(rubric: Rubric, step: Step, criteria: list[Criterion], clip_duration_s: float) -> str:
    """Pass B: inspect one step's clip and answer one question per criterion."""
    return (
        f"This silent clip, {clock(clip_duration_s)} (MM:SS.s) long, shows the step '{step.title}' from an attempt at "
        f"{rubric.title}. The step: {step.description}\n{_scenario(rubric)}\n"
        "Answer each question on its own, only from what you can see; one action may answer more than one question:\n"
        f"{_visual_questions(criteria)}\n\n"
        "For each criterionKey return a status:\n"
        "- 'performed' if you can clearly see the action done as described;\n"
        "- 'not_performed' if you can clearly see the step without the action, or the action done wrongly;\n"
        "- 'cannot_see' if the view, the lighting or the framing does not let you tell.\n"
        "For 'performed' and 'not_performed', give start and end: the times in this clip, as MM:SS.s from "
        f"00:00.0 to {clock(clip_duration_s)}, where the evidence is visible. Describe what you saw in one short factual sentence.\n"
        f"{_VIEW}"
    )


def step_recheck_prompt(rubric: Rubric, step: Step, criteria: list[Criterion], duration_s: float) -> str:
    """Pass B over the whole attempt, for a step pass A did not find.

    Unlike the inspection prompt it does not say the video shows the step: that would invite a "performed".
    """
    return (
        f"This silent video, {clock(duration_s)} (MM:SS.s) long, shows a whole attempt at {rubric.title}. A first look "
        f"did not find the step '{step.title}' in it: the step may be missing, brief, or done together with another "
        f"step. The step: {step.description}\n{_scenario(rubric)}\n"
        "Look through the whole video and answer each question on its own, only from what you can see; one action may "
        "answer more than one question:\n"
        f"{_visual_questions(criteria)}\n\n"
        "For each criterionKey return a status:\n"
        "- 'performed' if you can clearly see the action done as described, at any point in the video;\n"
        "- 'not_performed' if the video clearly shows the attempt and the action is never done, or is done wrongly;\n"
        "- 'cannot_see' if the view, the lighting or the framing does not let you tell.\n"
        "For 'performed' and 'not_performed', give start and end: the times in this video, as MM:SS.s from "
        f"00:00.0 to {clock(duration_s)}, where the evidence is visible. Describe what you saw in one short factual sentence.\n"
        f"{_VIEW}"
    )


def transcription_prompt(rubric: Rubric, duration_s: float) -> str:
    """Speech: timed, verbatim utterances, including code-mixed speech."""
    return (
        f"Transcribe this {clock(duration_s)} (MM:SS.s) audio recording of a "
        f"medical student practising {rubric.title}, "
        "possibly with a simulated patient, an instructor or other students nearby. Speech may be in Indian English, "
        "an Indian language, or a mix of them. Write English words in English and other words in Latin script as "
        "spoken (for example 'madad karo'). Return each utterance with its start and end as MM:SS.s from the start of "
        "the recording (for example 01:36.2 for 96.2 seconds). When an utterance is not wholly in English, also give "
        "english: what it means, in plain English (for example 'help me'); leave english empty for English lines. Leave "
        "out silences and noise. If nobody speaks, return an empty list."
    )


_CHECK_KIND = {
    ShownBy.SAYING: "to say",
    ShownBy.EXPLAINING: "to explain",
    ShownBy.DOING_AND_EXPLAINING: "to explain",
}


def _speech_check(criterion: Criterion) -> str:
    if criterion.spoken is None:  # an item shown by doing: only whether they talked about doing it
        return f"- criterionKey={criterion.key} (an action): the learner says they are doing it, will do it, or how: {criterion.title}"
    kind = _CHECK_KIND.get(criterion.shown_by, "to say") if criterion.shown_by else "to say"
    return f"- criterionKey={criterion.key} ({kind}): {criterion.spoken.description} (for example: {'; '.join(criterion.spoken.phrases[:6])})"


def speech_matching_prompt(rubric: Rubric, criteria: list[Criterion], utterances: list[Utterance]) -> str:
    """Speech matching: who said each line, and which lines mean what each check asks for."""
    lines = "\n".join(
        f"[{index}] {u.start_s:.1f}-{u.end_s:.1f} s, {_SPEAKERS.get(u.speaker, 'speaker unknown')}: {u.text}" + (f" (in English: {u.english})" if u.english else "")
        for index, u in enumerate(utterances)
    )
    checks = "\n".join(_speech_check(criterion) for criterion in criteria)
    return (
        f"This is the transcript of one attempt at: {rubric.title}.\n{_scenario(rubric)}"
        "It may be a skill-lab assessment, where the patient is a mannequin and the learner talks to the examiner, to an "
        "actor or to an imagined patient or parent, or a demonstration with an actor playing the patient. The learner "
        "is the person doing the procedure. Each line has its index, its time and, when microphone channels could tell, "
        "who spoke.\n\n"
        f"{lines}\n\n"
        "First, for every line, say who said it, judged from what is said and from the conversation: 'learner' for the "
        "person doing the procedure (introducing themselves as the clinician, explaining, asking, warning, reassuring, "
        "telling the patient what happens next); 'other' for anyone else (a patient or parent answering, an examiner or "
        "instructor asking or prompting); 'unknown' when you cannot tell.\n"
        "Then, for each check below, list the indexes of the lines that say what the check asks for, in any wording or "
        "language. Count a line only when its meaning clearly matches; talking about the same topic is not enough. List "
        "lines whoever spoke them. Return an empty list when no line matches. In a skill lab:\n"
        "- explaining the procedure to the patient or parent and checking they are happy to go ahead, or their agreeing, "
        "is verbal consent; no signature is needed;\n"
        "- explaining what they would do counts for a check to explain it, for example 'I would put numbing cream on "
        "first so it does not hurt';\n"
        "- for an action, list the lines where the learner says they are doing it, will do it, or how they do it.\n\n"
        f"{checks}\n\n"
        "Return one matches entry per criterionKey with utteranceIndexes and one short factual note, and one speakers "
        "entry per line with its index."
    )


def _checklist_source(file_name: str, text: str | None) -> str:
    return f"The checklist below was extracted from the file '{file_name}':\n<<<\n{text}\n>>>" if text else f"The checklist is in the attached file '{file_name}'."


def checklist_outline_prompt(file_name: str, text: str | None) -> str:
    """Checklist outline: which separate checklists (one per skill) a file holds."""
    return (
        f"{_checklist_source(file_name, text)}\n\n"
        "List the separate checklists in this file, in the file's order. A checklist is the list of items an examiner "
        "ticks while a student performs one skill or procedure. Headed sections of one skill's checklist (such as "
        "'Preparation' and 'Ventilation') belong to that one checklist. A list of skills, a table of contents, a cover "
        "page, session details or a marking key is not a checklist. For each checklist return title (the skill as the "
        "file names it, without a number in front and in normal capitalisation rather than all capitals), firstItem "
        "(its first item, at most 12 words) and itemCount (how many items it has, counting "
        "sub-items). If the file holds a single checklist, return just that one."
    )


def checklist_prompt(file_name: str, text: str | None, *, context: Sequence[ContextSource] = (), part: ChecklistPart | None = None) -> str:
    """Checklist reading: a faculty checklist (``part`` of the file) becomes steps and checkable items."""
    which = (
        f"The file holds {part.count} checklists. Read only checklist {part.number} of {part.count}, titled "
        f"'{part.title}', whose first item is '{part.first_item}'. Ignore the other checklists and the rest of the file.\n\n"
        if part
        else ""
    )
    background = ""
    if context:
        files = "\n\n".join(f"From '{item.file_name}':\n<<<\n{item.text}\n>>>" for item in context)
        background = (
            "The uploader added these files as background, such as session plans, learning objectives, lists of skills "
            "or equipment. Use them only to understand the checklist: the skill, the setting, the mannequin or task "
            "trainer, the equipment, and what the student is expected to do or say. Take every item from the checklist "
            f"alone and never add an item from the background.\n{files}\n\n"
        )
    return (
        f"{_checklist_source(file_name, text)}\n\n{which}{background}"
        "Students are assessed on this checklist in a skill lab: they perform the skill on a mannequin or task trainer "
        "that stands in for the patient the checklist describes (for example a child), while an examiner watches. There "
        "may be no real patient or parent, so a student explains to the examiner, to an actor or to an imagined patient "
        "or parent what they would do or say. Explaining shows knowledge; doing shows skill; they are checked apart.\n"
        "Group its items into steps in the order they are performed. A step is a phase a camera can show, such as "
        "'Preparation', 'Positioning the patient' or 'Inserting the cannula'; onCamera says in one or two sentences what "
        "the step looks like on video. Leave out marks, score columns, examiner instructions and the expected level of "
        "expertise. Lettered or numbered sub-items (i, ii, iii or a, b, c) are separate items when each is a separate "
        "action; keep the words of their parent item in their titles when they are needed to understand them.\n"
        "For every checklist item return:\n"
        "- text: the item as a clear title of at most 12 words, with its meaning kept: never narrow an item to leave "
        "out what another item also covers, and never widen it. This holds for its question, performedWhen and say too: "
        "a general item stays general, so for 'dispose of waste in the appropriate bin' anything the student throws "
        "away counts, sharps included, even when another item is about sharps alone;\n"
        "- checkable: false only when nothing the student does or says can show it (for example notes written after the "
        "session); such items are listed for the student, not checked;\n"
        "- shownBy, how the student shows the item in the skill lab:\n"
        "  'doing' for a hands-on action the mannequin allows, such as hand hygiene, putting on gloves, cleaning the "
        "skin, inserting a cannula, chest compressions or disposing of a needle: it must be seen, and saying it is not "
        "doing it;\n"
        "  'saying' for something done by speaking, such as introducing themselves, confirming identity, explaining the "
        "procedure, getting consent, warning, reassuring, asking about allergies, counting aloud or calling for help;\n"
        "  'explaining' for what cannot be done on a mannequin, so the student shows they know it by explaining what "
        "they would do (or by acting it out), such as letting a parent hold the child in a comfortable position, "
        "distraction, numbing cream for a child, choosing a vein starting from the hand or foot, or checking the limb "
        "for contraindications;\n"
        "  'doing_and_explaining' for an action the mannequin allows with a part it cannot show, which the student must "
        "explain, such as placing a tourniquet above the site (seen) not so tight that it stops the arterial pulse "
        "(explained);\n"
        "- critical: true when the checklist marks the item as critical, essential, mandatory or a fail point, and "
        "always for disposing of needles, other sharps and clinical waste in the right bin (never a general dustbin);\n"
        "- for 'doing', 'explaining' and 'doing_and_explaining': question, a yes/no question about what can be seen "
        "(for 'doing_and_explaining' only the action), and performedWhen, what must be visible for it to count. Both "
        "ask about the item's whole meaning, not only what other items leave out: never add words the item does not "
        "have, such as 'other', 'remaining', 'non-sharp' or 'apart from the needle'. Items are checked independently, "
        "so one action may count for two items; that is intended;\n"
        "- for 'saying', 'explaining' and 'doing_and_explaining': say, what the student should say or explain (for "
        "'doing_and_explaining' only the part a mannequin cannot show), and phrases, 3 to 8 short examples of how a "
        "student might say it in Indian English or a common mix with an Indian language (lowercase, no punctuation). "
        "In a skill lab, explaining the procedure and checking the patient or parent is happy to go ahead is verbal "
        "consent: a signature is never needed. For a child, explanations may be to the parent or to the child;\n"
        "- feedbackPerformed, feedbackNotPerformed and feedbackNotAssessable: one short sentence each, addressed to "
        "the student, for when the item was shown, was not, or could not be seen or heard; for 'explaining', say that "
        "they explained it or did not explain it;\n"
        "- after: only when the order matters, the earlier items that must be done before this one, each as its text "
        "exactly as you return it. The order matters when the checklist says so, or when doing it earlier would be unsafe "
        "or make it pointless, such as gloves after hand hygiene, inserting the cannula after the tourniquet is on, or "
        "releasing the tourniquet before flushing. Never list a later item, and leave it empty for items that may come "
        "at any point and for items shown by 'explaining';\n"
        "- unclear: one short sentence when an examiner watching a video could read the item two ways, or it does not "
        "say what counts as done; otherwise an empty string.\n"
        "Also return title, the skill's name (without a number in front, in normal capitalisation rather than all "
        "capitals); scenario: one sentence saying whom the mannequin stands in for and the setting, from the checklist "
        "and the background (for example 'a 4-year-old child who needs IV fluids, with a parent present'), or an empty "
        "string when they do not say; view: 'overhead' when the camera looks down at the hands only, "
        "'side_chest_height' for a person or mannequin on a couch, bed or the floor, otherwise 'other'."
    )


def _session(session_title: str | None, competencies: Sequence[str]) -> str:
    """The session and competencies the attempt was practised for, as lines of their own, or nothing."""
    lines = f"The session: {session_title.strip().rstrip('.')}.\n" if session_title and session_title.strip() else ""
    codes = [code.strip() for code in competencies if code.strip()]
    return lines + (f"Competencies: {', '.join(codes)}.\n" if codes else "")


def feedback_draft_prompt(
    rubric: Rubric,
    items: Sequence[Mapping[str, object]],
    done_well: Sequence[Mapping[str, object]],
    *,
    session_title: str | None = None,
    competencies: Sequence[str] = (),
) -> str:
    """Feedback draft: a tip for each item to improve, and a summary, for faculty to edit before the student reads them.

    ``items`` are the items to improve, most important first, as ``feedback_draft.tip_input`` builds them; ``done_well``
    the items the student did, most important first, each with its title and whether it is critical.
    """
    did = "\n".join(f"- {item['title']}{' (critical)' if item.get('critical') else ''}" for item in done_well) or "- none"
    to_improve = "\n".join(json.dumps(item, ensure_ascii=False) for item in items) or "none: the student did every item"
    return (
        f"A student practised: {rubric.title}.\n{_scenario(rubric)}{_session(session_title, competencies)}"
        "Students practise in a skill lab: they perform the skill on a mannequin or task trainer that stands in for the "
        "patient, while an examiner watches, and there may be no real patient or parent. Some items can be done on the "
        "mannequin and some can only be explained aloud. Explaining shows knowledge and doing shows skill: explaining an "
        "action is not doing it.\n\n"
        "A faculty member has reviewed the attempt. The items the student did, most important first:\n"
        f"{did}\n\n"
        "The items to improve, most important first, one JSON object per line:\n"
        f"{to_improve}\n\n"
        "Each item to improve gives its criterionKey, title, whether it is critical, its step (the part of the procedure), "
        "shownBy (how a student shows it in a skill lab) and its outcome: 'not_performed' (not shown) or 'not_assessable' "
        "(it could not be checked in the recording). changedByFaculty is true when the faculty member changed the result. "
        "Only when they did not change it are observed (what the review of the recording found), done (whether the "
        "action was seen done) and explained (whether the student explained it) given: true, false, or null when not "
        "known. The rest is what the checklist asks for: question, performedWhen, say, phrases, and feedbackLine (the "
        "faculty's own line for this outcome).\n\n"
        "For each item to improve, write one tip of at most 45 words, to the student ('you'), in plain English, kind and "
        "specific, without blame:\n"
        "- First say what was missing or wrong. Use observed only when it is given, and only for what the student did or "
        "did not do or say. When changedByFaculty is true, write only from what the checklist asks for.\n"
        "- Then say how to do it right next time, from what the checklist asks for.\n"
        "- For a critical item, add one short clause on why it matters for the safety of the patient or of staff.\n"
        "- For 'not_assessable', say how to make it checkable next time: keep your hands and the step in the camera's "
        "view, or say it aloud.\n"
        "- shownBy 'doing' is a hands-on action the mannequin allows: it must be done, and explaining it alone does not "
        "count. 'saying' is done by speaking: say it aloud. 'explaining' is what a mannequin cannot show: explain aloud "
        "what you would do. 'doing_and_explaining': do the action, and explain aloud the part a mannequin cannot show.\n"
        "- When done is true and explained is false, the fix is to explain it. When explained is true and done is false, "
        "the fix is to actually do it.\n\n"
        "Then write summary: 2 to 4 sentences to the student. Name 1 or 2 things they did well, from the items they did, "
        "in the order given. Then give the top 2 or 3 priorities, from the items to improve, in the order given. If there "
        "is nothing to improve, say so and encourage them to keep this standard. If they did none of the items, do not "
        "invent praise.\n\n"
        "Rules:\n"
        "- Use only the checklist and the results above. Never invent observations, times, doses or numbers that are not "
        "in them.\n"
        "- Never mention AI, models, runs, confidence or the video analysis: write about what the student did, not about "
        "how it was checked.\n"
        "- Never contradict an item's outcome: an item not performed was not done, and one not assessable could not be "
        "checked.\n"
        "- Return one tip for each criterionKey of the items to improve, with that criterionKey, and no other tips."
    )


def competency_check_prompt(items: Sequence[CompetencyItem]) -> str:
    """Competency check: does each code's text, in the curriculum version given, describe the skill it is mapped to."""
    lines = "\n".join(json.dumps({"key": item.key, "skill": item.skill, "code": item.code, "competency": item.description, "curriculum": item.curriculum}, ensure_ascii=False) for item in items)
    return (
        "Each line below is a skill as faculty named it, mapped to a competency code with that competency's text in the "
        "curriculum version given:\n"
        f"{lines}\n\n"
        "For each key return a verdict:\n"
        "- 'matches' when the competency is about performing, demonstrating or assessing this same skill, even if it is "
        "worded differently, is broader, or names the setting (for example 'Perform IV cannulation in a model' matches 'To "
        "access a vein for IV administration of medication or fluids in a child');\n"
        "- 'different' when the competency is about another task, such as a different procedure, or assessing or "
        "managing a condition rather than performing this skill (for example 'Assess for signs of severe dehydration' "
        "does not match IV access);\n"
        "- 'unsure' when the text is too short or too general to tell.\n"
        "Give one short reason per key, naming what the competency is about."
    )
