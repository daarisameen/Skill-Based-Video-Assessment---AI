"""Checklist files become rubrics; spoken checks of such rubrics are matched by meaning."""

# ruff: noqa: ARG002 - fakes keep the signatures of the interfaces they replace

from __future__ import annotations

import asyncio
import base64
import copy
import io
import json
import re
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from skillvideo_ai import api
from skillvideo_ai.adapters import ModelCallError, UsageRecord, build_checklist_language, build_language, build_speech, build_vision
from skillvideo_ai.checklist import (
    MAX_CHECKED_ITEMS,
    MAX_CHECKLIST_BYTES,
    MAX_CHECKLISTS_PER_FILE,
    MAX_CONTEXT_BYTES,
    MAX_CONTEXT_CHARS,
    MAX_CONTEXT_FILES,
    PARALLEL_CHECKLIST_READS,
    ChecklistDraft,
    ChecklistError,
    ContextSource,
    build_rubric,
    build_rubrics,
    draft_checklist,
    read_checklist_file,
    read_checklists,
    read_context_files,
)
from skillvideo_ai.config import ClinicalSkillsConfig, ModelChoice
from skillvideo_ai.fusion import FusionInputs, Utterance, fuse_criterion
from skillvideo_ai.media import MediaInfo
from skillvideo_ai.privacy import Placement
from skillvideo_ai.prompts import CHECKLIST_VERSION, checklist_outline_prompt, checklist_prompt, speech_matching_prompt, step_inspection_prompt
from skillvideo_ai.quality import evaluate_quality
from skillvideo_ai.rubric import RUBRICS_DIR, CameraView, CombineRule, EvidenceType, Outcome, Rubric, ShownBy, SpeechMatch, load_bundled_rubric
from skillvideo_ai.speech import MatchedSpeech, match_by_meaning, matched_criteria, meaning_criteria, speakers_from_content

SKILL_KEY = "checklist-0123456789"

SCENARIO = "A 4-year-old child who needs IV fluids, with a parent present"

DRAFT: dict[str, Any] = {
    "title": "IV cannulation",
    "scenario": SCENARIO,
    "view": "other",
    "steps": [
        {
            "title": "Preparation",
            "onCamera": "The student greets the patient and cleans their hands at the bedside.",
            "items": [
                {
                    "text": "Performs hand hygiene",
                    "shownBy": "doing",
                    "critical": True,
                    "question": "Does the student rub their hands with sanitiser?",
                    "performedWhen": "Both hands are rubbed together with sanitiser before touching the patient.",
                    "feedbackPerformed": "You cleaned your hands first.",
                    "feedbackNotPerformed": "Clean your hands before you touch the patient.",
                    "feedbackNotAssessable": "We could not see your hands being cleaned.",
                },
                {
                    "text": "Introduces self and confirms the patient's identity",
                    "shownBy": "saying",
                    "say": "The student says their name and asks the patient's name.",
                    "phrases": ["My name is", "  what is your name ", "what is your name", "aapka naam kya hai"],
                },
                {"text": "Documents the procedure in the case file", "checkable": False, "shownBy": "doing"},
            ],
        },
        {
            "title": "Procedure",
            "onCamera": "",
            "items": [
                {"text": "Explains the procedure and takes consent", "shownBy": "explaining", "question": "", "say": "", "phrases": []},
                {"text": "Explains the procedure and takes consent", "shownBy": "doing"},
            ],
        },
        {"title": "Afterwards", "items": [{"text": "Writes the note later", "checkable": False, "shownBy": "doing"}]},
    ],
}


def _draft(**overrides: Any) -> ChecklistDraft:
    data = copy.deepcopy(DRAFT)
    data.update(overrides)
    return ChecklistDraft.model_validate(data)


class FakeLanguage:
    """Answers ``answer``; the outline call lists ``outline`` (one checklist unless set), and ``parts`` answer by checklist number."""

    name = "vertex:fake-language"
    placement = Placement("vertex", "us-central1", self_hosted=False)

    def __init__(
        self,
        answer: dict[str, Any] | None = None,
        *,
        fail: bool = False,
        outline: list[str] | None = None,
        parts: dict[int, dict[str, Any]] | None = None,
        fail_part: int | None = None,
    ) -> None:
        self.answer = answer
        self.fail = fail
        self.outline = ["IV cannulation"] if outline is None else outline
        self.parts = parts or {}
        self.fail_part = fail_part
        self.calls: list[tuple[str, str, tuple[bytes, str] | None]] = []
        self.reading = 0
        self.most_reading = 0

    async def complete_json(self, stage: str, system: str, prompt: str, schema: type[BaseModel], attachment: tuple[bytes, str] | None = None) -> tuple[Any, UsageRecord]:
        self.calls.append((stage, prompt, attachment))
        usage = UsageRecord(stage, "vertex", "fake", 10, 5, 1.0)
        if self.fail:
            msg = "quota exhausted"
            raise ModelCallError(msg)
        if stage == "checklist_outline":
            entries = [{"title": title, "firstItem": f"First item of {title}", "itemCount": 3} for title in self.outline]
            return schema.model_validate({"checklists": entries}), usage
        part = _part(prompt)
        self.reading += 1
        self.most_reading = max(self.most_reading, self.reading)
        try:
            await asyncio.sleep(0.01)  # long enough for reads of several checklists to overlap
        finally:
            self.reading -= 1
        if part is not None and part == self.fail_part:
            msg = f"checklist {part} failed"
            raise ModelCallError(msg)
        return schema.model_validate(self.parts.get(part or 0, self.answer)), usage


def _part(prompt: str) -> int | None:
    found = re.search(r"Read only checklist (\d+) of \d+", prompt)
    return int(found.group(1)) if found else None


def _pdf(text: str | None) -> bytes:
    """A one-page PDF, with a line of text or blank (like a scan without a text layer)."""
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode() if text else b""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


# --- Reading the file -------------------------------------------------------------------------


def test_text_word_and_excel_checklists_are_read_as_text() -> None:
    text = read_checklist_file("osce.txt", b"1. Performs hand hygiene\n\n2.   Introduces self\n")
    assert text.text == "1. Performs hand hygiene\n2. Introduces self"
    assert text.attachment is None

    from docx import Document

    document = Document()
    document.add_paragraph("Hand hygiene station checklist")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "1", "Wets hands with water"
    table.cell(1, 0).text, table.cell(1, 1).text = "2", "Applies enough soap"
    buffer = io.BytesIO()
    document.save(buffer)
    word = read_checklist_file("station.docx", buffer.getvalue())
    assert "Hand hygiene station checklist" in (word.text or "")
    assert "2 | Applies enough soap" in (word.text or "")

    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["No", "Item", "Marks"])
    sheet.append([1, "Introduces self to the patient", 1])
    buffer = io.BytesIO()
    workbook.save(buffer)
    excel = read_checklist_file("marks.xlsx", buffer.getvalue())
    assert "1 | Introduces self to the patient | 1" in (excel.text or "")


def test_pdf_text_is_extracted_and_a_scan_goes_to_the_model() -> None:
    with_text = read_checklist_file("checklist.pdf", _pdf("Wash hands before touching the patient"))
    assert with_text.text == "Wash hands before touching the patient"
    scan = read_checklist_file("scan.pdf", _pdf(None))
    assert scan.text is None
    assert scan.attachment is not None
    assert scan.attachment[1] == "application/pdf"


def test_pdf_text_keeps_the_spaces_between_words(monkeypatch: pytest.MonkeyPatch) -> None:
    from skillvideo_ai import checklist

    pdf = _pdf("Identifies cardiac arrest - shouts and shakes")
    assert checklist._pdf_text(pdf).strip() == "Identifies cardiac arrest - shouts and shakes"

    def broken(_data: bytes) -> str:
        msg = "PDFium failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(checklist, "_pdfium_text", broken)  # pypdf reads it instead
    assert "cardiac arrest" in checklist._pdf_text(pdf)


def test_photos_go_to_the_model() -> None:
    photo = read_checklist_file("C:\\Users\\me\\Checklist.JPG", b"\xff\xd8\xff fake jpeg")
    assert photo.file_name.endswith("Checklist.JPG")
    assert photo.text is None
    assert photo.attachment == (b"\xff\xd8\xff fake jpeg", "image/jpeg")


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("old.doc", b"binary", "save the checklist as .docx"),
        ("tool.exe", b"binary", "Upload the checklist as a PDF"),
        ("empty.txt", b"", "empty"),
        ("short.txt", b"Hi", "No checklist text"),
        ("broken.docx", b"not a zip", "could not be opened"),
        ("huge.txt", b"x" * (MAX_CHECKLIST_BYTES + 1), "larger than"),
    ],
)
def test_unusable_files_are_explained(name: str, data: bytes, message: str) -> None:
    with pytest.raises(ChecklistError, match=message):
        read_checklist_file(name, data)


def test_the_model_reads_the_text_or_the_attached_file() -> None:
    language = FakeLanguage(DRAFT)
    draft, usage = asyncio.run(draft_checklist(language, read_checklist_file("osce.txt", b"1. Performs hand hygiene before touching")))
    assert draft.title == "IV cannulation"
    assert usage.stage == "checklist_reading"
    _, prompt, attachment = language.calls[0]
    assert "1. Performs hand hygiene before touching" in prompt
    assert attachment is None
    asyncio.run(draft_checklist(language, read_checklist_file("scan.png", b"png bytes")))
    assert language.calls[1][2] == (b"png bytes", "image/png")
    assert "attached file 'scan.png'" in language.calls[1][1]


def _docx(*paragraphs: str) -> bytes:
    from docx import Document

    document = Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_context_files_are_read_as_text_and_unusable_ones_are_explained() -> None:
    files = [
        ("C:\\plans\\CPR session plan.pdf", _pdf("Objectives: recognise cardiac arrest in a child")),
        ("skills.docx", _docx("List of skills", "1. Paediatric CPR", "2. Paediatric IV line")),
        ("notes.txt", b"Mannequin: infant, with a bag-valve-mask"),
        ("empty.txt", b""),
        ("photo.png", b"png bytes"),
    ]
    sources, notes = read_context_files(files)
    assert [source.file_name for source in sources] == ["CPR session plan.pdf", "skills.docx", "notes.txt"]
    assert sources[0].text == "Objectives: recognise cardiac arrest in a child"
    assert "2. Paediatric IV line" in sources[1].text
    assert notes == [
        "The context file empty.txt was not used: it is empty.",
        "The context file photo.png was not used: only PDF, Word (.docx), Excel (.xlsx) and text files can be used as context.",
    ]

    sources, notes = read_context_files([("scan.pdf", _pdf(None)), ("broken.docx", b"not a zip")])
    assert sources == []
    assert notes == [
        "The context file scan.pdf was not used: no text was found in it (it may be a scan or a photo).",
        "The context file broken.docx was not used: it could not be opened.",
    ]

    # Only the first files are read; the uploader is told.
    sources, notes = read_context_files([(f"plan{n}.txt", b"Objectives of the session") for n in range(1, MAX_CONTEXT_FILES + 2)])
    assert [source.file_name for source in sources] == [f"plan{n}.txt" for n in range(1, MAX_CONTEXT_FILES + 1)]
    assert notes == [f"Only the first {MAX_CONTEXT_FILES} context files were used."]


def test_long_context_is_cut_and_too_much_is_left_out() -> None:
    big = [(f"plan{n}.txt", b"Objective of the session. " * 2_000) for n in range(1, 4)]
    sources, notes = read_context_files(big)
    assert [len(source.text) for source in sources] == [MAX_CONTEXT_CHARS, MAX_CONTEXT_CHARS, 30_000 - 2 * MAX_CONTEXT_CHARS]
    assert notes == []
    sources, notes = read_context_files([*big, ("more.txt", b"Equipment: infant mannequin")])
    assert len(sources) == 3
    assert notes == ["The context file more.txt was not used: the context files together are too long."]
    _, notes = read_context_files([("huge.txt", b"x" * (MAX_CONTEXT_BYTES + 1))])
    assert notes == ["The context file huge.txt was not used: it is larger than 5 MB."]


def _report(into: list[UsageRecord]) -> Any:
    async def report(usage: UsageRecord) -> None:
        into.append(usage)

    return report


def test_a_file_with_one_checklist_is_read_in_one_call_after_the_outline() -> None:
    language = FakeLanguage(DRAFT)
    usages: list[UsageRecord] = []
    context = [ContextSource("plan.pdf", "Objectives: insert a cannula in an adult")]
    drafts = asyncio.run(read_checklists(language, read_checklist_file("osce.txt", b"1. Performs hand hygiene before touching"), context, _report(usages)))
    assert [draft.title for draft in drafts] == ["IV cannulation"]
    assert [stage for stage, _, _ in language.calls] == ["checklist_outline", "checklist_reading"]
    assert [usage.stage for usage in usages] == ["checklist_outline", "checklist_reading"]
    prompt = language.calls[1][1]
    assert "Read only checklist" not in prompt
    assert "From 'plan.pdf':\n<<<\nObjectives: insert a cannula in an adult\n>>>" in prompt
    assert "never add an item from the background" in prompt

    # An outline that names no checklist still reads the file as one.
    language = FakeLanguage(DRAFT, outline=[" "])
    drafts = asyncio.run(read_checklists(language, read_checklist_file("osce.txt", b"1. Performs hand hygiene before touching"), [], _report([])))
    assert len(drafts) == 1
    assert "From '" not in language.calls[1][1]


def test_each_checklist_of_a_file_is_read_on_its_own_in_parallel() -> None:
    titles = ["Paediatric resuscitation", "Paediatric IV line", "Neonatal resuscitation", "Wound suturing", "Hand hygiene"]
    parts = {n: {**DRAFT, "title": title} for n, title in enumerate(titles, start=1)}
    language = FakeLanguage(DRAFT, outline=titles, parts=parts)
    usages: list[UsageRecord] = []
    drafts = asyncio.run(read_checklists(language, read_checklist_file("skill lab.txt", b"1. Checks responsiveness\n2. Calls for help"), [], _report(usages)))
    assert [draft.title for draft in drafts] == titles  # the file's order, whichever read finished first
    assert len(usages) == len(titles) + 1
    assert language.most_reading == PARALLEL_CHECKLIST_READS
    prompts = sorted(prompt for stage, prompt, _ in language.calls if stage == "checklist_reading")
    assert "The file holds 5 checklists. Read only checklist 2 of 5, titled 'Paediatric IV line', whose first item is 'First item of Paediatric IV line'." in prompts[1]


def test_too_many_checklists_or_a_failed_read_stop_the_upload() -> None:
    source = read_checklist_file("skill lab.txt", b"1. Checks responsiveness\n2. Calls for help")
    many = FakeLanguage(DRAFT, outline=[f"Skill {n}" for n in range(MAX_CHECKLISTS_PER_FILE + 1)])
    with pytest.raises(ChecklistError, match=f"holds {MAX_CHECKLISTS_PER_FILE + 1} checklists; upload at most {MAX_CHECKLISTS_PER_FILE}"):
        asyncio.run(read_checklists(many, source, [], _report([])))
    assert [stage for stage, _, _ in many.calls] == ["checklist_outline"]

    failing = FakeLanguage(DRAFT, outline=["CPR", "IV line", "NRP"], fail_part=2)
    with pytest.raises(ModelCallError, match="checklist 2 failed"):
        asyncio.run(read_checklists(failing, source, [], _report([])))


# --- Building the rubric ----------------------------------------------------------------------


def test_checklist_becomes_a_valid_rubric() -> None:
    rubric, warnings = build_rubric(_draft(), SKILL_KEY)

    assert rubric.reference == f"{SKILL_KEY}@v1"
    assert rubric.title == "IV cannulation"
    assert [step.key for step in rubric.steps] == ["preparation", "procedure"]  # the step with nothing checkable is left out
    assert rubric.steps[1].description == "The learner does this: Procedure."
    keys = [criterion.key for criterion in rubric.criteria]
    assert keys == ["performs_hand_hygiene", "introduces_self_and_confirms_the_patient_s_ident", "explains_the_procedure_and_takes_consent", "explains_the_procedure_and_takes_consent_2"]

    hygiene = rubric.criterion("performs_hand_hygiene")
    assert (hygiene.shown_by, hygiene.evidence) == (ShownBy.DOING, EvidenceType.SEEN)
    assert hygiene.critical
    assert hygiene.visual is not None
    assert hygiene.spoken is None
    assert hygiene.feedback.not_performed == "Clean your hands before you touch the patient."

    identity = rubric.criteria[1]
    assert (identity.shown_by, identity.evidence) == (ShownBy.SAYING, EvidenceType.HEARD)
    assert identity.spoken is not None
    assert identity.spoken.match is SpeechMatch.MEANING
    assert identity.spoken.phrases == ["my name is", "what is your name", "aapka naam kya hai"]

    consent = rubric.criteria[2]  # the model left out the details: code fills them in
    assert (consent.shown_by, consent.evidence, consent.combine) == (ShownBy.EXPLAINING, EvidenceType.BOTH, CombineRule.ANY)
    assert consent.visual is not None
    assert consent.visual.question == "Is this done: Explains the procedure and takes consent?"
    assert consent.spoken is not None
    assert consent.spoken.description == "The learner explains this: Explains the procedure and takes consent."
    assert consent.spoken.phrases == ["explains the procedure and takes consent"]
    assert consent.feedback.performed == "Explained: Explains the procedure and takes consent."
    assert consent.feedback.not_performed == "Not explained: Explains the procedure and takes consent."
    assert rubric.scenario == SCENARIO

    assert rubric.capture.check_hands is False
    assert rubric.capture.face_blur is False  # faces are never blurred
    assert rubric.capture.min_fps == 10.0
    assert rubric.capture.max_duration_s == 900.0
    assert warnings == ["Not checked, because a video cannot show it: Documents the procedure in the case file; Writes the note later."]

    # What is stored with a skill and sent back with each job validates and hashes the same.
    again = Rubric.model_validate(json.loads(json.dumps(rubric.model_dump(mode="json", by_alias=True))))
    assert again.content_hash() == rubric.content_hash()
    assert meaning_criteria(rubric) == [identity, consent]
    assert matched_criteria(rubric) == rubric.criteria  # actions too: whether they were explained is reported


def test_each_way_of_showing_an_item_gets_its_own_evidence() -> None:
    items = [
        {"text": "Puts on gloves", "shownBy": "doing"},
        {"text": "Confirms the child's name with the parent", "shownBy": "saying"},
        {"text": "Applies numbing cream", "shownBy": "explaining"},
        {"text": "Places tourniquet without arterial occlusion", "shownBy": "doing_and_explaining", "say": "Says it must not stop the pulse."},
    ]
    rubric, _ = build_rubric(_draft(steps=[{"title": "Cannulation", "items": items}]), SKILL_KEY)
    shown = {criterion.title: (criterion.shown_by, criterion.evidence, criterion.combine, criterion.visual is not None, criterion.spoken is not None) for criterion in rubric.criteria}
    assert shown == {
        "Puts on gloves": (ShownBy.DOING, EvidenceType.SEEN, CombineRule.ALL, True, False),
        "Confirms the child's name with the parent": (ShownBy.SAYING, EvidenceType.HEARD, CombineRule.ALL, False, True),
        "Applies numbing cream": (ShownBy.EXPLAINING, EvidenceType.BOTH, CombineRule.ANY, True, True),
        "Places tourniquet without arterial occlusion": (ShownBy.DOING_AND_EXPLAINING, EvidenceType.BOTH, CombineRule.ALL, True, True),
    }
    tourniquet = rubric.criteria[3]
    assert tourniquet.spoken is not None
    assert tourniquet.spoken.description == "Says it must not stop the pulse."
    assert tourniquet.feedback.performed == "Done: Places tourniquet without arterial occlusion."


def test_a_general_item_is_not_narrowed_to_what_other_items_leave_out() -> None:
    items = [
        {"text": "Dispose of the needle in a sharps box", "shownBy": "doing", "question": "Does the needle go into the sharps box?", "performedWhen": "The needle is dropped into the sharps box."},
        {
            "text": "Dispose of waste in appropriate waste disposal bin",
            "shownBy": "doing",
            "question": "Did the student discard non-sharp clinical waste into the bin?",
            "performedWhen": "Swabs, packaging and gloves go into the clinical waste bin.",  # narrowed too, without a word to show it
        },
        {"text": "Put non-sharp waste in the clinical waste bin", "shownBy": "doing", "question": "Do swabs and other non-sharp waste go into the clinical waste bin?"},
        {"text": "Explains how waste is sorted", "shownBy": "explaining", "say": "Says everything except the needle goes in the yellow bin."},
    ]
    rubric, _ = build_rubric(_draft(steps=[{"title": "Clearing up", "items": items}]), SKILL_KEY)
    sharps, waste, non_sharp, sorting = (criterion.visual for criterion in rubric.criteria)
    assert sharps is not None
    assert sharps.question == "Does the needle go into the sharps box?"
    assert waste is not None  # its own words, not the narrowed ones
    assert waste.question == "Is this done: Dispose of waste in appropriate waste disposal bin?"
    assert waste.performed_when == "The learner visibly does this: Dispose of waste in appropriate waste disposal bin."
    assert non_sharp is not None  # the item itself is about non-sharp waste
    assert non_sharp.question == "Do swabs and other non-sharp waste go into the clinical waste bin?"
    assert sorting is not None
    spoken = rubric.criteria[3].spoken
    assert spoken is not None
    assert spoken.description == "The learner explains this: Explains how waste is sorted."


def test_an_item_whose_evidence_does_not_fit_how_it_is_shown_is_refused() -> None:
    rubric, _ = build_rubric(_draft(), SKILL_KEY)
    raw = rubric.model_dump(mode="json", by_alias=True)
    raw["criteria"][2]["combine"] = "all"  # explaining is shown by either, never by both
    with pytest.raises(ValueError, match="an item shown by explaining needs evidence 'both' with combine 'any'"):
        Rubric.model_validate(raw)
    raw = rubric.model_dump(mode="json", by_alias=True)
    raw["criteria"][0]["shownBy"] = "saying"
    with pytest.raises(ValueError, match="an item shown by saying needs evidence 'heard'"):
        Rubric.model_validate(raw)


def test_a_checklist_without_a_scenario_has_none() -> None:
    rubric, _ = build_rubric(_draft(scenario="  "), SKILL_KEY)
    assert rubric.scenario is None
    assert "scenario" not in json.dumps(rubric.model_dump(mode="json", by_alias=True, exclude_none=True))


def test_several_checklists_get_numbered_keys_and_one_that_cannot_be_checked_is_left_out() -> None:
    single, notes = build_rubrics([_draft()], SKILL_KEY)
    assert [rubric.skill_key for rubric, _ in single] == [SKILL_KEY]
    assert notes == []

    paperwork = _draft(title="Consent", steps=[{"title": "Paperwork", "items": [{"text": "Signs the form", "checkable": False, "shownBy": "doing"}]}])
    built, notes = build_rubrics([_draft(title="CPR"), paperwork, _draft(title="NRP")], SKILL_KEY)
    assert [(rubric.skill_key, rubric.title) for rubric, _ in built] == [(f"{SKILL_KEY}-1", "CPR"), (f"{SKILL_KEY}-3", "NRP")]
    assert built[0][1][0].startswith("Not checked")
    assert len(notes) == 1
    assert notes[0].startswith("Consent was left out: None of this checklist's items")

    with pytest.raises(ChecklistError, match="None of this checklist's items"):
        build_rubrics([paperwork, paperwork], SKILL_KEY)


@pytest.mark.parametrize(
    ("written", "title"),
    [
        ("3. NEONATAL RESUSCITATION", "NEONATAL RESUSCITATION"),
        ("II) Paediatric IV line insertion", "Paediatric IV line insertion"),
        ("Station 2: Infant CPR", "Infant CPR"),
        ("b - Neonatal resuscitation", "Neonatal resuscitation"),
        ("12-lead ECG recording", "12-lead ECG recording"),
        ("I.V. cannulation", "I.V. cannulation"),
        ("3D ultrasound", "3D ultrasound"),
        ("1. IV", "1. IV"),
    ],
)
def test_the_number_in_front_of_a_checklist_is_not_part_of_the_skill_name(written: str, title: str) -> None:
    rubric, _ = build_rubric(_draft(title=written), SKILL_KEY)
    assert rubric.title == title


def test_checklist_prompts_ask_for_names_without_numbers_in_normal_capitalisation() -> None:
    for prompt in (checklist_outline_prompt("checklist.pdf", "1. CPR"), checklist_prompt("checklist.pdf", "1. CPR")):
        assert "without a number in front" in prompt
        assert "normal capitalisation rather than all capitals" in prompt


def test_the_checklist_prompt_describes_the_skill_lab() -> None:
    prompt = checklist_prompt("checklist.pdf", "1. Applies EMLA cream")
    assert CHECKLIST_VERSION == "checklist/v6"
    assert "on a mannequin or task trainer that stands in for the patient" in prompt
    assert "Explaining shows knowledge; doing shows skill" in prompt
    for way in ("'doing'", "'saying'", "'explaining'", "'doing_and_explaining'"):
        assert way in prompt
    assert "never narrow an item" in prompt
    assert "This holds for its question, performedWhen and say too" in prompt
    assert "always for disposing of needles, other sharps and clinical waste in the right bin" in prompt
    assert "a signature is never needed" in prompt
    assert "scenario: one sentence" in prompt


def test_the_scenario_is_given_to_the_vision_and_speech_prompts() -> None:
    rubric, _ = build_rubric(_draft(), SKILL_KEY)
    step = rubric.steps[0]
    inspection = step_inspection_prompt(rubric, step, [rubric.criteria[0]], 12.0)
    assert f"The scenario: {SCENARIO}." in inspection
    matching = speech_matching_prompt(rubric, matched_criteria(rubric), TRANSCRIPT)
    assert f"The scenario: {SCENARIO}." in matching
    assert "criterionKey=performs_hand_hygiene (an action): the learner says they are doing it, will do it, or how: Performs hand hygiene" in matching
    assert "criterionKey=explains_the_procedure_and_takes_consent (to explain):" in matching
    assert "one speakers entry per line" in matching
    assert "is verbal consent" in matching
    bare, _ = build_rubric(_draft(scenario=""), SKILL_KEY)
    assert "The scenario" not in step_inspection_prompt(bare, bare.steps[0], [bare.criteria[0]], 12.0)


def test_overhead_views_and_odd_titles_get_keys() -> None:
    draft = _draft(view="overhead", title="?", steps=[{"title": "✋", "items": [{"text": "हाथ धोना", "shownBy": "doing"}, {"text": "हाथ सुखाना", "shownBy": "doing"}]}])
    rubric, warnings = build_rubric(draft, SKILL_KEY)
    assert rubric.capture.view is CameraView.OVERHEAD
    assert rubric.capture.face_blur is False
    assert rubric.title == "Uploaded checklist"
    assert [step.key for step in rubric.steps] == ["step"]
    assert [criterion.key for criterion in rubric.criteria] == ["item", "item_2"]
    assert warnings == []


def test_checklists_that_cannot_be_checked_are_refused() -> None:
    nothing = _draft(steps=[{"title": "Paperwork", "items": [{"text": "Completes the logbook", "checkable": False, "shownBy": "doing"}]}])
    with pytest.raises(ChecklistError, match="None of this checklist's items"):
        build_rubric(nothing, SKILL_KEY)
    many = _draft(steps=[{"title": "Everything", "items": [{"text": f"Item number {n}", "shownBy": "doing"} for n in range(MAX_CHECKED_ITEMS + 1)]}])
    with pytest.raises(ChecklistError, match="split it"):
        build_rubric(many, SKILL_KEY)
    with pytest.raises(ChecklistError, match="valid rubric"):
        build_rubric(_draft(), "Not A Key")


# --- Rubric options ---------------------------------------------------------------------------


def test_new_options_at_their_defaults_keep_the_hash() -> None:
    raw = json.loads((RUBRICS_DIR / "bls-adult-mannequin.v1.json").read_text(encoding="utf-8"))
    original = Rubric.model_validate(raw).content_hash()
    explicit = copy.deepcopy(raw)
    explicit["capture"]["checkHands"] = True
    for criterion in explicit["criteria"]:
        if "spoken" in criterion:
            criterion["spoken"]["match"] = "phrases"
    assert Rubric.model_validate(explicit).content_hash() == original
    explicit["scenario"] = None
    for criterion in explicit["criteria"]:
        criterion["shownBy"] = None
    assert Rubric.model_validate(explicit).content_hash() == original  # rubrics stored before shownBy keep their hash
    changed = copy.deepcopy(raw)
    changed["capture"]["checkHands"] = False
    assert Rubric.model_validate(changed).content_hash() != original
    with_scenario = copy.deepcopy(raw)
    with_scenario["scenario"] = "An adult mannequin on the floor"
    assert Rubric.model_validate(with_scenario).content_hash() != original


def test_hands_are_not_required_when_the_checklist_says_so() -> None:
    rubric, _ = build_rubric(_draft(), SKILL_KEY)
    info = MediaInfo(120.0, 1280, 720, 30.0, "h264", has_audio=True, audio_channels=1, audio_sample_rate=16000)
    report = evaluate_quality(info=info, rubric=rubric, lumas=[120.0] * 50, audio=None, hands_per_frame=[0] * 50, attempt_card=None, expected_card=None)
    assert "hands_in_frame" not in {check.key for check in report.checks}
    bls = load_bundled_rubric("bls-adult-mannequin.v1")
    report = evaluate_quality(info=info, rubric=bls, lumas=[120.0] * 50, audio=None, hands_per_frame=[0] * 50, attempt_card=None, expected_card=None)
    assert next(check for check in report.checks if check.key == "hands_in_frame").passed is False


# --- Matching speech by meaning ---------------------------------------------------------------

TRANSCRIPT = [
    Utterance(1.0, 2.5, "Good morning, I am the doctor from the medicine ward.", "learner"),
    Utterance(3.0, 4.0, "And you are the patient for the cannula, right?", "learner"),
    Utterance(5.0, 6.0, "Shall I explain what I am going to do?", "other"),
    Utterance(7.0, 8.0, "Is it okay if I put a small needle in your hand?", "learner"),
]


def test_matching_keeps_only_real_lines_and_known_checks() -> None:
    rubric, _ = build_rubric(_draft(), SKILL_KEY)
    hygiene, identity, consent, consent_done = (criterion.key for criterion in matched_criteria(rubric))
    answer = {
        "matches": [{"criterionKey": identity, "utteranceIndexes": [0, 1, 9, -1]}, {"criterionKey": "made_up", "utteranceIndexes": [2]}],
        "speakers": [{"index": 0, "speaker": "learner"}, {"index": 2, "speaker": "other"}, {"index": 9, "speaker": "learner"}, {"index": 3}],
    }
    language = FakeLanguage(answer)
    found, usage = asyncio.run(match_by_meaning(language, rubric, TRANSCRIPT))
    assert found == MatchedSpeech({hygiene: [], identity: [0, 1], consent: [], consent_done: []}, {0: "learner", 2: "other", 3: "unknown"})
    assert usage.stage == "speech_matching"
    prompt = language.calls[0][1]
    assert "[2] 5.0-6.0 s, someone else: Shall I explain" in prompt
    assert f"criterionKey={identity} (to say):" in prompt


def test_without_a_learner_channel_the_speakers_come_from_what_was_said() -> None:
    lines = [Utterance(u.start_s, u.end_s, u.text) for u in TRANSCRIPT]  # no channel: nobody is known
    assert [u.speaker for u in speakers_from_content(lines, {0: "learner", 2: "other"})] == ["learner", "unknown", "other", "unknown"]
    assert [u.text for u in speakers_from_content(lines, {})] == [u.text for u in TRANSCRIPT]


def _heard_inputs(rubric: Rubric, **kwargs: Any) -> FusionInputs:
    data: dict[str, Any] = {"rubric": rubric, "duration_s": 20.0, "steps": None, "vision_unavailable_reason": "off", "utterances": TRANSCRIPT}
    data.update(kwargs)
    return FusionInputs(**data)


def test_lines_matched_by_meaning_count_with_their_own_words() -> None:
    rubric, _ = build_rubric(_draft(), SKILL_KEY)
    identity = rubric.criteria[1]
    finding = fuse_criterion(identity, _heard_inputs(rubric, speech_matches={identity.key: [0, 1]}))
    assert finding.outcome is Outcome.PERFORMED
    assert [evidence.note for evidence in finding.evidence] == ["Good morning, I am the doctor from the medicine ward.", "And you are the patient for the cannula, right?"]
    assert finding.reason == 'Heard "Good morning, I am the doctor from the medicine ward.".'

    assert (finding.shown_by, finding.done, finding.explained) == (ShownBy.SAYING, None, True)

    unmatched = fuse_criterion(identity, _heard_inputs(rubric, speech_matches={identity.key: []}))
    assert unmatched.outcome is Outcome.NOT_PERFORMED
    assert unmatched.explained is False

    consent = rubric.criteria[2]
    by_other = fuse_criterion(consent, _heard_inputs(rubric, speech_matches={consent.key: [2]}))
    assert by_other.outcome is Outcome.NOT_PERFORMED
    assert "said_by_other_speaker" in by_other.flags


def test_without_the_language_model_only_phrases_count() -> None:
    rubric, _ = build_rubric(_draft(), SKILL_KEY)
    identity = rubric.criteria[1]
    missing = fuse_criterion(identity, _heard_inputs(rubric, speech_matching_unavailable_reason="The language model failed: quota."))
    assert missing.outcome is Outcome.NOT_ASSESSABLE
    assert "speech_matching_unavailable" in missing.flags
    assert missing.reason == "The language model failed: quota."
    said = [Utterance(1.0, 2.0, "Hello, my name is Asha", "learner")]
    phrase = fuse_criterion(identity, _heard_inputs(rubric, utterances=said))
    assert phrase.outcome is Outcome.PERFORMED


def test_phrase_checks_ignore_the_language_model() -> None:
    bls = load_bundled_rubric("bls-adult-mannequin.v1")
    help_called = bls.criterion("help_called")
    finding = fuse_criterion(help_called, _heard_inputs(bls, utterances=TRANSCRIPT, speech_matches={help_called.key: [0]}))
    assert finding.outcome is Outcome.NOT_PERFORMED  # nobody said a help phrase; the model cannot add one


# --- The endpoint -----------------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, FastAPI]:
    """The endpoints with a fake model; model usage goes to ``app.state.usages`` instead of the usage log."""
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    app.dependency_overrides[api.get_language_model] = lambda: FakeLanguage(DRAFT)
    app.state.usages = []

    async def record(usage: UsageRecord) -> None:
        app.state.usages.append(usage)

    monkeypatch.setattr(api, "log_model_usage", record)
    return TestClient(app), app


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _body(name: str = "osce.txt", data: bytes = b"1. Performs hand hygiene\n2. Introduces self", key: str = SKILL_KEY, context: list[tuple[str, bytes]] | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"fileName": name, "contentBase64": _b64(data), "skillKey": key}
    if context is not None:
        body["contextFiles"] = [{"fileName": file_name, "contentBase64": _b64(content)} for file_name, content in context]
    return body


def test_endpoint_returns_a_validated_rubric(client: tuple[TestClient, FastAPI]) -> None:
    http, app = client
    response = http.post("/api/v1/clinical-skills/rubrics/from-checklist", json=_body())
    assert response.status_code == 200, response.text
    assert [usage.stage for usage in app.state.usages] == ["checklist_outline", "checklist_reading"]
    body = response.json()
    assert body["model"] == "vertex:fake-language"
    assert body["warnings"] == []
    checklist = body["checklists"][0]
    assert len(body["checklists"]) == 1
    assert checklist["reference"] == f"{SKILL_KEY}@v1"
    assert checklist["warnings"][0].startswith("Not checked")
    rubric = Rubric.model_validate(checklist["rubric"])
    assert checklist["contentHash"] == rubric.content_hash()
    validated = http.post("/api/v1/clinical-skills/rubrics/validate", json=checklist["rubric"]).json()
    assert validated["valid"] is True


def test_endpoint_reads_several_checklists_with_context(client: tuple[TestClient, FastAPI]) -> None:
    http, app = client
    language = FakeLanguage(DRAFT, outline=["CPR", "IV line", "NRP"], parts={n: {**DRAFT, "title": title} for n, title in enumerate(["CPR", "IV line", "NRP"], start=1)})
    app.dependency_overrides[api.get_language_model] = lambda: language
    context = [("plan.txt", b"Objectives: paediatric resuscitation on an infant mannequin"), ("photo.jpg", b"jpeg")]
    response = http.post("/api/v1/clinical-skills/rubrics/from-checklist", json=_body(data=b"1. Checks responsiveness\n2. Calls for help", context=context))
    assert response.status_code == 200, response.text
    body = response.json()
    assert [(item["rubric"]["skillKey"], item["rubric"]["title"]) for item in body["checklists"]] == [(f"{SKILL_KEY}-1", "CPR"), (f"{SKILL_KEY}-2", "IV line"), (f"{SKILL_KEY}-3", "NRP")]
    assert body["warnings"] == ["The context file photo.jpg was not used: only PDF, Word (.docx), Excel (.xlsx) and text files can be used as context."]
    assert [usage.stage for usage in app.state.usages] == ["checklist_outline", *["checklist_reading"] * 3]
    assert all("From 'plan.txt':" in prompt for stage, prompt, _ in language.calls if stage == "checklist_reading")


def test_endpoint_refuses_unusable_context_files(client: tuple[TestClient, FastAPI]) -> None:
    http, _ = client
    bad = http.post("/api/v1/clinical-skills/rubrics/from-checklist", json={**_body(), "contextFiles": [{"fileName": "plan.pdf", "contentBase64": "***"}]})
    assert bad.status_code == 400
    assert "contextFiles" in bad.json()["detail"]
    large = http.post("/api/v1/clinical-skills/rubrics/from-checklist", json=_body(context=[("plan.txt", b"x" * (MAX_CONTEXT_BYTES + 1))]))
    assert large.status_code == 413
    assert large.json()["detail"] == "The context file plan.txt is larger than 5 MB."
    many = http.post("/api/v1/clinical-skills/rubrics/from-checklist", json=_body(context=[(f"plan{n}.txt", b"Objectives") for n in range(MAX_CONTEXT_FILES + 1)]))
    assert many.status_code == 422
    long_key = http.post("/api/v1/clinical-skills/rubrics/from-checklist", json=_body(key="k" * 61))
    assert long_key.status_code == 422


def test_endpoint_explains_what_went_wrong(client: tuple[TestClient, FastAPI]) -> None:
    http, app = client
    unsupported = http.post("/api/v1/clinical-skills/rubrics/from-checklist", json=_body(name="old.doc"))
    assert unsupported.status_code == 422
    assert ".docx" in unsupported.json()["detail"]
    bad = http.post("/api/v1/clinical-skills/rubrics/from-checklist", json={**_body(), "contentBase64": "***"})
    assert bad.status_code == 400
    bad_key = http.post("/api/v1/clinical-skills/rubrics/from-checklist", json=_body(key="Bad Key"))
    assert bad_key.status_code == 422

    app.dependency_overrides[api.get_language_model] = lambda: FakeLanguage(fail=True)
    failed = http.post("/api/v1/clinical-skills/rubrics/from-checklist", json=_body())
    assert failed.status_code == 502
    assert "Try again" in failed.json()["detail"]

    del app.dependency_overrides[api.get_language_model]
    app.dependency_overrides[api.get_clinical_skills_config] = lambda: ClinicalSkillsConfig(vision=ModelChoice.parse("none"))
    off = http.post("/api/v1/clinical-skills/rubrics/from-checklist", json=_body())
    assert off.status_code == 503
    assert "switched off" in off.json()["detail"]


def test_without_vertex_every_model_uses_the_gemini_api() -> None:
    vertex = ModelChoice.parse("vertex:gemini-3.5-flash")
    vertex_without_project = ClinicalSkillsConfig(vision=vertex, speech=vertex, google_api_key="test-key")
    for build in (build_vision, build_speech, build_language, build_checklist_language):
        model, reason = build(vertex_without_project)
        assert reason is None
        assert model is not None
        assert model.placement.provider == "google"
    language, _ = build_language(vertex_without_project)
    assert language is not None
    assert language.name == "google:gemini-3.5-flash"


def test_without_a_key_no_model_is_available_and_the_reason_says_what_to_set() -> None:
    for build in (build_vision, build_speech, build_language, build_checklist_language):
        model, why = build(ClinicalSkillsConfig())
        assert model is None
        assert "GOOGLE_API_KEY" in (why or "")
    vertex_only = ClinicalSkillsConfig(vision=ModelChoice.parse("vertex:gemini-3.5-flash"))
    nothing, why = build_checklist_language(vertex_only)
    assert nothing is None
    assert "CLINICAL_SKILLS_VERTEX_PROJECT" in (why or "")


# --- Order rules and unclear items ------------------------------------------------------------


ORDERED_DRAFT: dict[str, Any] = {
    "title": "IV cannulation",
    "steps": [
        {
            "title": "Preparation",
            "items": [
                {"text": "Performs hand hygiene", "shownBy": "doing"},
                {"text": "Explains the procedure", "shownBy": "explaining"},
            ],
        },
        {
            "title": "Cannulation",
            "items": [
                {"text": "Ties the tourniquet", "shownBy": "doing", "after": ["performs hand hygiene"]},
                {
                    "text": "Inserts the cannula",
                    "shownBy": "doing",
                    "after": ["Tourniquet", "Explains the procedure", "Removes the tourniquet", "Ties the tourniquet", "..."],
                    "unclear": "  Whether the flashback must be seen  ",
                },
                {"text": "Removes the tourniquet", "shownBy": "doing", "after": ["Inserts the cannula"]},
                {"text": "Thanks the patient", "shownBy": "explaining", "after": ["Inserts the cannula"]},
            ],
        },
    ],
}


def test_order_rules_name_earlier_items_only_and_unclear_items_are_noted() -> None:
    rubric, warnings = build_rubric(ChecklistDraft.model_validate(ORDERED_DRAFT), "iv-cannulation")
    keys = {criterion.title: criterion.key for criterion in rubric.criteria}
    after = {criterion.title: criterion.after for criterion in rubric.criteria}
    assert after == {
        "Performs hand hygiene": [],
        "Explains the procedure": [],
        "Ties the tourniquet": [keys["Performs hand hygiene"]],
        # By containment; an explained item is never a rule (students explain at any time); a later item is left out.
        "Inserts the cannula": [keys["Ties the tourniquet"]],
        "Removes the tourniquet": [keys["Inserts the cannula"]],
        "Thanks the patient": [],
    }
    assert warnings == [
        'Unclear: "Inserts the cannula": Whether the flashback must be seen.',
        'No order rule for "Inserts the cannula" after "Removes the tourniquet": no earlier item has that text.',
        'No order rule for "Inserts the cannula" after "...": no earlier item has that text.',
    ]


def test_a_checklist_without_order_rules_has_none_in_its_rubric() -> None:
    plain = copy.deepcopy(ORDERED_DRAFT)
    for step in plain["steps"]:
        for item in step["items"]:
            item.pop("after", None)
    rubric, _ = build_rubric(ChecklistDraft.model_validate(plain), "iv-cannulation")
    assert all(not criterion.after for criterion in rubric.criteria)
    assert "after" not in json.dumps(rubric.model_dump(by_alias=True, exclude_defaults=True))
