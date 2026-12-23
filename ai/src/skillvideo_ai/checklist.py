"""From a faculty checklist file to a rubric the pipeline can score.

Someone uploads the checklist the skill is assessed against: a PDF, a Word or
Excel file, plain text, or a photo. Its
text is extracted here when the file has any; otherwise the file itself goes
to the language model, which can read scanned PDFs and photos (Gemini only).
Optional context files (a session plan, a list of skills) add background that
helps the model understand the checklist; items never come from them.

One file may hold several checklists, one per skill. A first, short call lists
them; each is then read on its own (in parallel), so a long file does not
become one slow answer, and each becomes its own rubric. The model groups a
checklist's items into steps a camera can show and says, for each item, how a
student shows it in a skill lab, where the patient is a mannequin: by doing it,
by saying it, by explaining it (what a mannequin cannot show), or by doing it
and explaining the part a mannequin cannot show. It adds the question the
vision pass asks and the words the speech matching listens for, and the
scenario (whom the mannequin stands in for). Code then builds the rubric:
keys, the evidence each way of showing an item needs, the capture settings and
the feedback fallbacks are decided here, not by the model, and the rubric is
validated like any other.

Spoken checks of a checklist rubric are matched by meaning, so a student
who says the right thing in their own words gets credit; the phrases the
model suggests are only examples.
"""

from __future__ import annotations

import asyncio
import io
import re
from dataclasses import dataclass
from pathlib import PurePath
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, ValidationError

from skillvideo_ai import prompts
from skillvideo_ai.rubric import (
    EVIDENCE_FOR,
    CameraView,
    CaptureSpec,
    Criterion,
    EvidenceType,
    FeedbackLines,
    Rubric,
    ShownBy,
    SpeechMatch,
    SpokenCheck,
    Step,
    VisualCheck,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from skillvideo_ai.adapters import LanguageModel, UsageRecord

MAX_CHECKLIST_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 60_000
MIN_TEXT_CHARS = 20
MAX_CHECKED_ITEMS = 60
MAX_PHRASES = 10
MAX_TITLE_CHARS = 160
MAX_SCENARIO_CHARS = 300
MAX_KEY_CHARS = 48
CHECKLIST_MIN_DURATION_S = 5.0
CHECKLIST_MAX_DURATION_S = 900.0
CHECKLIST_MIN_FPS = 10.0
MAX_CHECKLISTS_PER_FILE = 8
PARALLEL_CHECKLIST_READS = 4
MAX_CONTEXT_FILES = 5
MAX_CONTEXT_BYTES = 5 * 1024 * 1024
MAX_CONTEXT_CHARS = 12_000  # per file
MAX_CONTEXT_TOTAL_CHARS = 30_000

TEXT_SUFFIXES = {".txt", ".md", ".csv", ".tsv"}
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
SUPPORTED_SUFFIXES = {".pdf", ".docx", ".xlsx", *TEXT_SUFFIXES, *IMAGE_TYPES}
CONTEXT_SUFFIXES = {".pdf", ".docx", ".xlsx", *TEXT_SUFFIXES}

CAPTURE_INSTRUCTIONS = [
    "Keep everything the checklist asks for inside the frame, in good light.",
    "Speak clearly: what you say is checked as well as what you do.",
]

_NON_KEY = re.compile(r"[^a-z0-9]+")
_SPACES = re.compile(r"\s+")
# The number a file puts in front of a checklist's name: "3. ", "II) ", "B - ", "Station 2: ".
# Words that narrow an item to what other items leave out ("non-sharp waste"). The model adds them to a general item's
# question to keep it apart from a specific neighbour, which left "dispose of waste in the right bin" unanswerable.
_NARROWING = re.compile(r"\bnon[- ]?sharps?\b|\bother than\b|\bapart from\b|\bexcept\b|\bexcluding\b|\bbesides\b", re.IGNORECASE)
_NUMBERING = re.compile(r"^(?:(?:checklist|skill|station|part)\s+)?(?:\d{1,2}|[ivx]{1,4}|[a-h])\s*[.):\-\u2013]\s+", re.IGNORECASE)


class ChecklistError(ValueError):
    """The checklist cannot be turned into a rubric; the message is for the person who uploaded it."""


# --- What the language model returns --------------------------------------------------------


class DraftItem(BaseModel):
    text: str
    checkable: bool = True
    shownBy: Literal["doing", "saying", "explaining", "doing_and_explaining"]
    critical: bool = False
    question: str = ""
    performedWhen: str = ""
    say: str = ""
    phrases: list[str] = Field(default_factory=list)
    feedbackPerformed: str = ""
    feedbackNotPerformed: str = ""
    feedbackNotAssessable: str = ""
    after: list[str] = Field(default_factory=list, description="Earlier items that must be done before this one, as their text")
    unclear: str = Field(default="", description="What is ambiguous about the item for an examiner watching a video; empty when it is clear")


class DraftStep(BaseModel):
    title: str
    onCamera: str = ""
    items: list[DraftItem]


class ChecklistDraft(BaseModel):
    title: str
    scenario: str = ""
    view: Literal["overhead", "side_chest_height", "other"] = "other"
    steps: list[DraftStep]


class OutlineEntry(BaseModel):
    title: str
    firstItem: str = ""
    itemCount: int = 0


class ChecklistOutline(BaseModel):
    """The separate checklists one file holds, in the file's order."""

    checklists: list[OutlineEntry]


# --- Reading the file -------------------------------------------------------------------------


@dataclass(frozen=True)
class ChecklistSource:
    """The checklist as the model will read it: its text, or the file itself when it has no text."""

    file_name: str
    text: str | None
    attachment: tuple[bytes, str] | None = None


@dataclass(frozen=True)
class ContextSource:
    """Background the uploader added to help read the checklist, such as a session plan; never a source of items."""

    file_name: str
    text: str


@dataclass(frozen=True)
class ChecklistPart:
    """Which of a file's checklists one reading call is about, when the file holds several."""

    number: int
    count: int
    title: str
    first_item: str


def _clean(text: str) -> str:
    lines = (_SPACES.sub(" ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def _pdf_text(data: bytes) -> str:
    """PDFium's text, which keeps the spaces between words that pypdf drops for some fonts; pypdf if PDFium fails."""
    try:
        return _pdfium_text(data)
    except Exception:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)


def _pdfium_text(data: bytes) -> str:
    import pypdfium2 as pdfium  # Apache-2.0/BSD

    document = pdfium.PdfDocument(data)
    try:
        pages = []
        for index in range(len(document)):
            page = document[index]
            text_page = page.get_textpage()
            try:
                pages.append(text_page.get_text_bounded())
            finally:
                text_page.close()
                page.close()
        return "\n".join(pages)
    finally:
        document.close()


def _docx_text(data: bytes) -> str:
    from docx import Document

    document = Document(io.BytesIO(data))
    lines = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            cells = list(dict.fromkeys(cell.text.strip() for cell in row.cells if cell.text.strip()))
            if cells:
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def _xlsx_text(data: bytes) -> str:
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    lines = []
    for sheet in workbook.worksheets:
        for row in sheet.iter_rows(values_only=True):
            cells = [str(value).strip() for value in row if value is not None and str(value).strip()]
            if cells:
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def _plain_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def read_checklist_file(file_name: str, data: bytes) -> ChecklistSource:
    """Extract the checklist's text, or keep a scanned PDF or a photo for the model to read."""
    name = PurePath(file_name).name or "checklist"
    suffix = PurePath(name).suffix.lower()
    if not data:
        msg = "The checklist file is empty."
        raise ChecklistError(msg)
    if len(data) > MAX_CHECKLIST_BYTES:
        msg = f"The checklist file is larger than {MAX_CHECKLIST_BYTES // (1024 * 1024)} MB."
        raise ChecklistError(msg)
    if suffix == ".doc":
        msg = "Old Word files (.doc) cannot be read; save the checklist as .docx or PDF."
        raise ChecklistError(msg)
    if suffix not in SUPPORTED_SUFFIXES:
        msg = "Upload the checklist as a PDF, Word (.docx), Excel (.xlsx), text file or a photo (PNG or JPEG)."
        raise ChecklistError(msg)
    if suffix in IMAGE_TYPES:
        return ChecklistSource(name, None, (data, IMAGE_TYPES[suffix]))
    try:
        text = _extract_text(suffix, data)
    except Exception as error:
        msg = f"The checklist file could not be opened ({type(error).__name__}). Check that it is not damaged or password-protected."
        raise ChecklistError(msg) from error
    text = _clean(text)
    if len(text) >= MIN_TEXT_CHARS:
        return ChecklistSource(name, text[:MAX_TEXT_CHARS])
    if suffix == ".pdf":
        return ChecklistSource(name, None, (data, "application/pdf"))  # a scan: the model reads the pages
    msg = "No checklist text was found in the file."
    raise ChecklistError(msg)


def _extract_text(suffix: str, data: bytes) -> str:
    if suffix == ".pdf":
        return _pdf_text(data)
    if suffix == ".docx":
        return _docx_text(data)
    if suffix == ".xlsx":
        return _xlsx_text(data)
    return _plain_text(data)


def _context_text(name: str, data: bytes) -> tuple[str, str | None]:
    """A context file's text, or why it cannot be used."""
    suffix = PurePath(name).suffix.lower()
    if not data:
        return "", "it is empty"
    if len(data) > MAX_CONTEXT_BYTES:
        return "", f"it is larger than {MAX_CONTEXT_BYTES // (1024 * 1024)} MB"
    if suffix not in CONTEXT_SUFFIXES:
        return "", "only PDF, Word (.docx), Excel (.xlsx) and text files can be used as context"
    try:
        text = _clean(_extract_text(suffix, data))
    except Exception:
        return "", "it could not be opened"
    if len(text) < MIN_TEXT_CHARS:
        return "", "no text was found in it (it may be a scan or a photo)"
    return text, None


def read_context_files(files: list[tuple[str, bytes]]) -> tuple[list[ContextSource], list[str]]:
    """The text of each context file, and notes for the uploader about files that could not be used."""
    sources: list[ContextSource] = []
    notes: list[str] = []
    room = MAX_CONTEXT_TOTAL_CHARS
    for file_name, data in files[:MAX_CONTEXT_FILES]:
        name = PurePath(file_name.replace("\\", "/")).name or "context"
        text, problem = _context_text(name, data)
        if problem is None and room < MIN_TEXT_CHARS:
            problem = "the context files together are too long"
        if problem is not None:
            notes.append(f"The context file {name} was not used: {problem}.")
            continue
        text = text[: min(MAX_CONTEXT_CHARS, room)]
        room -= len(text)
        sources.append(ContextSource(name, text))
    if len(files) > MAX_CONTEXT_FILES:
        notes.append(f"Only the first {MAX_CONTEXT_FILES} context files were used.")
    return sources, notes


async def outline_checklists(language: LanguageModel, source: ChecklistSource) -> tuple[ChecklistOutline, UsageRecord]:
    """Ask the language model which separate checklists the file holds."""
    return await language.complete_json(
        "checklist_outline",
        prompts.CHECKLIST_SYSTEM,
        prompts.checklist_outline_prompt(source.file_name, source.text),
        ChecklistOutline,
        source.attachment,
    )


async def draft_checklist(
    language: LanguageModel,
    source: ChecklistSource,
    context: list[ContextSource] | None = None,
    part: ChecklistPart | None = None,
) -> tuple[ChecklistDraft, UsageRecord]:
    """Ask the language model to structure the checklist (``part`` of the file when it holds several)."""
    return await language.complete_json(
        "checklist_reading",
        prompts.CHECKLIST_SYSTEM,
        prompts.checklist_prompt(source.file_name, source.text, context=context or [], part=part),
        ChecklistDraft,
        source.attachment,
    )


async def read_checklists(
    language: LanguageModel,
    source: ChecklistSource,
    context: list[ContextSource],
    report: Callable[[UsageRecord], Awaitable[None]],
) -> list[ChecklistDraft]:
    """Every checklist in the file, in the file's order; ``report`` receives each model call's usage."""
    outline, usage = await outline_checklists(language, source)
    await report(usage)
    entries = [entry for entry in outline.checklists if entry.title.strip()]
    if len(entries) > MAX_CHECKLISTS_PER_FILE:
        msg = f"The file holds {len(entries)} checklists; upload at most {MAX_CHECKLISTS_PER_FILE} in one file."
        raise ChecklistError(msg)
    if len(entries) <= 1:  # one checklist, or none the outline could name: read the file as one checklist
        draft, usage = await draft_checklist(language, source, context)
        await report(usage)
        return [draft]

    slots = asyncio.Semaphore(PARALLEL_CHECKLIST_READS)

    async def read(part: ChecklistPart) -> ChecklistDraft:
        async with slots:
            draft, usage = await draft_checklist(language, source, context, part)
        await report(usage)
        return draft

    parts = [ChecklistPart(number, len(entries), _line(entry.title), _line(entry.firstItem)) for number, entry in enumerate(entries, start=1)]
    results = await asyncio.gather(*(read(part) for part in parts), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return [result for result in results if isinstance(result, ChecklistDraft)]


# --- Building the rubric ----------------------------------------------------------------------


def _line(text: str, limit: int = MAX_TITLE_CHARS) -> str:
    """One line of plain text, shortened at a word boundary."""
    single = _SPACES.sub(" ", text).strip()
    if len(single) <= limit:
        return single
    return single[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def _skill_title(text: str) -> str:
    """The skill's name as one line, without the number the file put in front of it ("3. Neonatal resuscitation")."""
    line = _line(text)
    name = _NUMBERING.sub("", line, count=1).strip()
    return name if len(name) >= 3 else line  # noqa: PLR2004


def _key(text: str, taken: set[str], fallback: str) -> str:
    base = _NON_KEY.sub("_", text.lower()).strip("_")[:MAX_KEY_CHARS].strip("_") or fallback
    key, number = base, 2
    while key in taken:
        key, number = f"{base}_{number}", number + 1
    taken.add(key)
    return key


def _sentence(text: str, fallback: str) -> str:
    line = _line(text, 400)
    return line if len(line) >= 5 else fallback  # noqa: PLR2004 - the rubric's minimum lengths


def _narrows(text: str, item: str) -> bool:
    """True when ``text`` narrows the item with words the item itself does not have."""
    return bool({word.lower() for word in _NARROWING.findall(text)} - {word.lower() for word in _NARROWING.findall(item)})


def _phrases(item: DraftItem) -> list[str]:
    seen: dict[str, None] = {}
    for phrase in item.phrases:
        cleaned = _line(phrase.lower(), 80)
        if cleaned:
            seen.setdefault(cleaned, None)
    if not seen:
        seen[_line((item.say or item.text).lower(), 80)] = None
    return list(seen)[:MAX_PHRASES]


def _criterion(item: DraftItem, key: str, step_key: str, title: str) -> Criterion:
    shown_by = ShownBy(item.shownBy)
    evidence, combine = EVIDENCE_FOR[shown_by]
    has_visual = evidence in {EvidenceType.SEEN, EvidenceType.BOTH}
    has_spoken = evidence in {EvidenceType.HEARD, EvidenceType.BOTH}
    explaining = shown_by in {ShownBy.EXPLAINING, ShownBy.DOING_AND_EXPLAINING}
    # A question narrowed to what other items leave out comes with a narrowed performedWhen, often with no word giving
    # it away ("swabs, packaging and gloves go in the bin"), so both fall back to the item's own words.
    narrowed = _narrows(item.question, item.text) or _narrows(item.performedWhen, item.text)
    question, performed_when = f"Is this done: {title}?", f"The learner visibly does this: {title}."
    visual = (
        VisualCheck(
            question=question if narrowed else _sentence(item.question, question),
            performed_when=performed_when if narrowed else _sentence(item.performedWhen, performed_when),
        )
        if has_visual
        else None
    )
    say = f"The learner explains this: {title}." if explaining else f"The learner says this: {title}."
    spoken = (
        SpokenCheck(
            description=say if _narrows(item.say, item.text) else _sentence(item.say, say),
            phrases=_phrases(item),
            match=SpeechMatch.MEANING,
        )
        if has_spoken
        else None
    )
    return Criterion(
        key=key,
        step_key=step_key,
        title=title,
        evidence=evidence,
        critical=item.critical,
        combine=combine,
        visual=visual,
        spoken=spoken,
        feedback=FeedbackLines(
            performed=_sentence(item.feedbackPerformed, f"Explained: {title}." if shown_by is ShownBy.EXPLAINING else f"Done: {title}."),
            not_performed=_sentence(item.feedbackNotPerformed, f"Not explained: {title}." if shown_by is ShownBy.EXPLAINING else f"Not done: {title}."),
            not_assessable=_sentence(item.feedbackNotAssessable, f"This could not be checked in the video: {title}."),
        ),
        shown_by=shown_by,
    )


def build_rubrics(drafts: list[ChecklistDraft], skill_key: str) -> tuple[list[tuple[Rubric, list[str]]], list[str]]:
    """One rubric per checklist, keyed ``skill_key`` (one checklist) or ``skill_key-<n>``, and notes for the file.

    A checklist of a file with several that cannot be checked from a video is left out with a note; the file is refused
    only when none of its checklists can be.
    """
    if len(drafts) == 1:
        return [build_rubric(drafts[0], skill_key)], []
    built: list[tuple[Rubric, list[str]]] = []
    problems: list[ChecklistError] = []
    notes: list[str] = []
    for number, draft in enumerate(drafts, start=1):
        try:
            built.append(build_rubric(draft, f"{skill_key}-{number}"))
        except ChecklistError as error:
            problems.append(error)
            notes.append(f"{_skill_title(draft.title) or f'Checklist {number}'} was left out: {error}")
    if not built:
        raise problems[0]
    return built, notes


def build_rubric(draft: ChecklistDraft, skill_key: str, *, version: int = 1) -> tuple[Rubric, list[str]]:
    """The rubric for ``draft``, and notes for the uploader (such as items no video can show)."""
    try:
        return _build_rubric(draft, skill_key, version)
    except ValidationError as error:
        first = error.errors()[0]
        msg = f"The checklist could not be turned into a valid rubric ({'.'.join(str(part) for part in first['loc'])}: {first['msg']})."
        raise ChecklistError(msg) from error


def _build_rubric(draft: ChecklistDraft, skill_key: str, version: int) -> tuple[Rubric, list[str]]:
    steps: list[Step] = []
    criteria: list[Criterion] = []
    step_keys: set[str] = set()
    criterion_keys: set[str] = set()
    skipped: list[str] = []
    placed: list[DraftItem] = []
    for draft_step in draft.steps:
        items = []
        for item in draft_step.items:
            title = _line(item.text)
            if len(title) < 3:  # noqa: PLR2004 - the rubric's minimum title length
                continue
            if item.checkable:
                items.append((item, title))
            else:
                skipped.append(title)
        if not items:
            continue
        step_title = _line(draft_step.title) if len(_line(draft_step.title)) >= 3 else items[0][1]  # noqa: PLR2004
        step_key = _key(step_title, step_keys, "step")
        steps.append(Step(key=step_key, title=step_title, description=_sentence(draft_step.onCamera, f"The learner does this: {step_title}.")))
        criteria.extend(_criterion(item, _key(title, criterion_keys, "item"), step_key, title) for item, title in items)
        placed.extend(item for item, _ in items)
    criteria, order_notes = _with_order(criteria, placed)

    if not criteria:
        msg = "None of this checklist's items can be checked from a video with sound."
        raise ChecklistError(msg)
    if len(criteria) > MAX_CHECKED_ITEMS:
        msg = f"The checklist has {len(criteria)} items; split it into checklists of at most {MAX_CHECKED_ITEMS} items."
        raise ChecklistError(msg)

    view = CameraView(draft.view)
    title = _skill_title(draft.title) if len(_skill_title(draft.title)) >= 3 else "Uploaded checklist"  # noqa: PLR2004
    rubric = Rubric(
        skill_key=skill_key,
        title=title,
        version=version,
        capture=CaptureSpec(
            view=view,
            min_duration_s=CHECKLIST_MIN_DURATION_S,
            max_duration_s=CHECKLIST_MAX_DURATION_S,
            min_fps=CHECKLIST_MIN_FPS,
            check_hands=False,
            instructions=CAPTURE_INSTRUCTIONS,
        ),
        steps=steps,
        criteria=criteria,
        notes="Generated from an uploaded checklist by the language model. Each item says how it is shown in a skill lab (by doing, saying or explaining it); spoken checks are matched by meaning.",
        scenario=_line(draft.scenario, MAX_SCENARIO_CHARS) or None,
    )
    warnings = [f"Not checked, because a video cannot show it: {'; '.join(skipped)}."] if skipped else []
    warnings.extend(f'Unclear: "{criterion.title}": {_line(item.unclear, 300).rstrip(".")}.' for criterion, item in zip(criteria, placed) if _line(item.unclear))
    warnings.extend(order_notes)
    return rubric, warnings


def _match_text(text: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", text.casefold()).split())


def _with_order(criteria: list[Criterion], items: list[DraftItem]) -> tuple[list[Criterion], list[str]]:
    """The criteria with the order rules the model gave, each naming earlier items only, and notes on rules left out.

    The model names earlier items by their text. A rule naming a later item, the item itself, an item shown by
    explaining (students explain at any time), or text no earlier item has, is left out with a note: faculty set the
    order when they approve the checklist.
    """
    result: list[Criterion] = []
    notes: list[str] = []
    for index, (criterion, item) in enumerate(zip(criteria, items)):
        if not item.after or criterion.shown_by is ShownBy.EXPLAINING:
            result.append(criterion)
            continue
        earlier = {_match_text(other.title): other for other in criteria[:index]}
        earlier.update({_match_text(source.text): other for other, source in zip(criteria[:index], items[:index])})
        keys: list[str] = []
        for text in item.after:
            wanted = _match_text(text)
            match = earlier.get(wanted) if wanted else None
            match = match or next((other for name, other in earlier.items() if wanted and name and (wanted in name or name in wanted)), None)
            if match is None:
                notes.append(f'No order rule for "{criterion.title}" after "{_line(text, 80)}": no earlier item has that text.')
            elif match.shown_by is not ShownBy.EXPLAINING and match.key not in keys:
                keys.append(match.key)
        result.append(criterion.model_copy(update={"after": keys}) if keys else criterion)
    return result, notes
