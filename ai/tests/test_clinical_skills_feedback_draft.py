"""Feedback drafts for faculty: which items get a tip, the rules, the merge of the model's answer, and the endpoint."""

# ruff: noqa: ARG002 - fakes keep the signatures of the interfaces they replace

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from skillvideo_ai import api, feedback_draft
from skillvideo_ai.adapters import ModelCallError, UsageRecord
from skillvideo_ai.checklist import ChecklistDraft, build_rubric
from skillvideo_ai.config import ClinicalSkillsConfig, ModelChoice
from skillvideo_ai.feedback_draft import (
    FeedbackDraft,
    ItemResult,
    draft_feedback,
    item_results,
    items_done_well,
    items_to_improve,
    rules_draft,
    rules_summary,
    rules_tip,
    tip_input,
)
from skillvideo_ai.models import MAX_FEEDBACK_FINDINGS, FeedbackContext, FeedbackFinding
from skillvideo_ai.privacy import Placement
from skillvideo_ai.prompts import FEEDBACK_DRAFT_SYSTEM, FEEDBACK_DRAFT_VERSION
from skillvideo_ai.rubric import Outcome, load_bundled_rubric

SCENARIO = "A 4-year-old child who needs IV fluids, with a parent present"

CHECKLIST: dict[str, Any] = {
    "title": "Paediatric IV cannulation",
    "scenario": SCENARIO,
    "view": "other",
    "steps": [
        {
            "title": "Preparation",
            "onCamera": "The student cleans their hands and greets the child and the parent.",
            "items": [
                {
                    "text": "Hand hygiene",
                    "shownBy": "doing",
                    "critical": True,
                    "question": "Does the student rub their hands with sanitiser?",
                    "performedWhen": "Both hands are rubbed together with sanitiser before touching the patient.",
                    "feedbackNotPerformed": "Clean your hands before you touch the patient.",
                    "feedbackNotAssessable": "Your hands could not be seen being cleaned.",
                },
                {
                    "text": "Introduces self",
                    "shownBy": "saying",
                    "say": "The student says their name and role to the parent.",
                    "phrases": ["my name is", "i am the doctor"],
                    "feedbackNotPerformed": "Introduce yourself to the parent and the child.",
                },
                {
                    "text": "Parent holds child",
                    "shownBy": "explaining",
                    "say": "The student explains that the parent can hold the child on their lap.",
                    "phrases": ["you can hold her on your lap"],
                },
            ],
        },
        {
            "title": "Cannulation",
            "onCamera": "The student ties a tourniquet, inserts the cannula and disposes of the needle.",
            "items": [
                {
                    "text": "Tourniquet",
                    "shownBy": "doing_and_explaining",
                    "question": "Is a tourniquet tied above the site?",
                    "performedWhen": "A tourniquet is tied 5 to 10 cm above the chosen site.",
                    "say": "The student explains that the tourniquet must not stop the arterial pulse.",
                    "phrases": ["not so tight that it stops the pulse"],
                },
                {
                    "text": "Inserts cannula",
                    "shownBy": "doing",
                    "question": "Is the cannula inserted into the vein?",
                    "performedWhen": "The cannula goes into the vein at a low angle, with flashback seen.",
                },
                {
                    "text": "Sharps into sharps bin",
                    "shownBy": "doing",
                    "critical": True,
                    "question": "Does the needle go into the sharps bin?",
                    "performedWhen": "The needle goes straight into the sharps bin.",
                    "feedbackNotPerformed": "Put the needle straight into the sharps bin.",
                    "feedbackNotAssessable": "The sharps bin was not in view.",
                },
            ],
        },
    ],
}
RUBRIC, _ = build_rubric(ChecklistDraft.model_validate(CHECKLIST), "paediatric-iv")
RUBRIC_JSON = RUBRIC.model_dump(mode="json", by_alias=True)
KEYS = ["hand_hygiene", "introduces_self", "parent_holds_child", "tourniquet", "inserts_cannula", "sharps_into_sharps_bin"]
TOURNIQUET_REASON = "Done, but not explained: the part a mannequin cannot show was not said."
HYGIENE_REASON = "Seen done in every inspection."


def _finding(key: str, outcome: str, reason: str = "", **fields: Any) -> dict[str, Any]:
    """A finding shaped like one in result.json, with the keys a draft does not use."""
    evidence = [{"startS": 1.0, "endS": 2.5, "modality": "seen", "note": "Seen."}]
    return {"criterionKey": key, "outcome": outcome, "uncertain": False, "flags": [], "evidence": evidence, "runs": [], "reason": reason, **fields}


FINDINGS = [
    _finding("hand_hygiene", "performed", HYGIENE_REASON, shownBy="doing", done=True, explained=None),
    _finding("introduces_self", "not_performed", "The learner did not say it.", shownBy="saying", done=None, explained=False),
    _finding("parent_holds_child", "not_assessable", "No speech was heard in the recording.", shownBy="explaining", done=None, explained=None),
    _finding("tourniquet", "not_performed", TOURNIQUET_REASON, shownBy="doing_and_explaining", done=True, explained=False),
    _finding("inserts_cannula", "performed", "Seen.", shownBy="doing", done=True, explained=True),
    _finding("sharps_into_sharps_bin", "not_assessable", "The step could not be seen in the recording.", shownBy="doing", done=None, explained=None),
    _finding("not_in_the_rubric", "not_performed", "Not an item of this rubric."),
]

TIPS = {
    "sharps_into_sharps_bin": "Keep the sharps bin and your hands in the camera's view as you drop the needle straight in; this protects you and others from needlestick injuries.",
    "introduces_self": "Start by telling the parent and the child your name and role, so they know who is caring for them.",
    "parent_holds_child": "Say aloud that the parent can hold the child on their lap, so it can be heard and checked.",
    "tourniquet": "You tied the tourniquet above the site; next time also explain aloud that it must not be so tight that it stops the pulse.",
}
SUMMARY = "You cleaned your hands and inserted the cannula well. Next time, keep the sharps bin in view, introduce yourself, and explain what a mannequin cannot show."


class FakeLanguage:
    """Answers ``answer``, or raises ``error``, after ``delay_s``; keeps each call's stage, system text and prompt."""

    name = "vertex:fake-language"
    placement = Placement("vertex", "us-central1", self_hosted=False)

    def __init__(self, answer: dict[str, Any] | None = None, *, error: BaseException | None = None, delay_s: float = 0.0) -> None:
        self.answer = answer
        self.error = error
        self.delay_s = delay_s
        self.calls: list[tuple[str, str, str]] = []

    async def complete_json(self, stage: str, system: str, prompt: str, schema: type[BaseModel], attachment: tuple[bytes, str] | None = None) -> tuple[Any, UsageRecord]:
        self.calls.append((stage, system, prompt))
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return schema.model_validate(self.answer), UsageRecord(stage, "vertex", "fake", 900, 300, 1.0)


def _answer(tips: dict[str, str] | None = None, summary: str = SUMMARY) -> dict[str, Any]:
    return {"summary": summary, "tips": [{"criterionKey": key, "text": text} for key, text in (TIPS if tips is None else tips).items()]}


def _findings(findings: list[dict[str, Any]] | None = None) -> list[FeedbackFinding]:
    return [FeedbackFinding.model_validate(finding) for finding in (FINDINGS if findings is None else findings)]


def _results(findings: list[dict[str, Any]] | None = None, outcomes: dict[str, Outcome] | None = None) -> list[ItemResult]:
    return item_results(RUBRIC, _findings(findings), outcomes or {})


def _draft(
    language: FakeLanguage | None,
    *,
    findings: list[dict[str, Any]] | None = None,
    outcomes: dict[str, Outcome] | None = None,
    context: FeedbackContext | None = None,
    usages: list[UsageRecord] | None = None,
) -> FeedbackDraft:
    async def report(usage: UsageRecord) -> None:
        if usages is not None:
            usages.append(usage)

    return asyncio.run(draft_feedback(language, RUBRIC, _findings(findings), outcomes or {}, context, report))


def _keys(results: list[ItemResult]) -> list[str]:
    return [result.criterion.key for result in results]


# --- Which items get a tip --------------------------------------------------------------------


def test_only_items_missed_or_not_checkable_get_a_tip_critical_first() -> None:
    assert [criterion.key for criterion in RUBRIC.criteria] == KEYS
    results = _results()
    assert _keys(results) == KEYS  # the finding for a key the rubric does not have is ignored
    assert _keys(items_to_improve(results)) == ["sharps_into_sharps_bin", "introduces_self", "parent_holds_child", "tourniquet"]
    assert _keys(items_done_well(results)) == ["hand_hygiene", "inserts_cannula"]

    # An item with neither a finding nor a faculty outcome has no outcome: no tip, and it is not counted.
    without = _results([finding for finding in FINDINGS if finding["criterionKey"] != "tourniquet"])
    assert "tourniquet" not in _keys(without)
    # A second finding for the same key is ignored.
    twice = _results([_finding("tourniquet", "performed"), *FINDINGS])
    assert "tourniquet" not in _keys(items_to_improve(twice))


def test_a_faculty_outcome_replaces_the_ais_and_hides_what_the_ai_found() -> None:
    outcomes = {"hand_hygiene": Outcome.NOT_PERFORMED, "introduces_self": Outcome.PERFORMED, "tourniquet": Outcome.NOT_PERFORMED, "not_in_the_rubric": Outcome.PERFORMED}
    results = _results(outcomes=outcomes)
    # Hand hygiene now needs a tip and comes first (critical, earlier in the rubric); the introduction no longer does.
    assert _keys(items_to_improve(results)) == ["hand_hygiene", "sharps_into_sharps_bin", "parent_holds_child", "tourniquet"]
    by_key = {result.criterion.key: result for result in results}

    changed = tip_input(RUBRIC, by_key["hand_hygiene"])
    assert changed == {
        "criterionKey": "hand_hygiene",
        "title": "Hand hygiene",
        "critical": True,
        "step": "Preparation",
        "shownBy": "doing",
        "outcome": "not_performed",
        "changedByFaculty": True,
        "question": "Does the student rub their hands with sanitiser?",
        "performedWhen": "Both hands are rubbed together with sanitiser before touching the patient.",
        "feedbackLine": "Clean your hands before you touch the patient.",
    }

    kept = tip_input(RUBRIC, by_key["tourniquet"])  # faculty gave the same outcome as the AI
    assert kept["changedByFaculty"] is False
    assert (kept["observed"], kept["done"], kept["explained"]) == (TOURNIQUET_REASON, True, False)
    assert kept["say"] == "The student explains that the tourniquet must not stop the arterial pulse."
    assert kept["feedbackLine"] == "Not done: Tourniquet."

    # Faculty decided an item the AI said nothing about: nothing was observed, and done/explained are unknown.
    alone = tip_input(RUBRIC, item_results(RUBRIC, [], {"inserts_cannula": "not_assessable"})[0])  # type: ignore[dict-item]
    assert (alone["outcome"], alone["changedByFaculty"], alone["done"], alone["explained"]) == ("not_assessable", False, None, None)
    assert "observed" not in alone


def test_what_a_reason_says_about_how_the_attempt_was_checked_is_left_out() -> None:
    reasons = {
        "introduces_self": "The inspections did not agree: 2 saw it done, 1 could not tell.",
        "parent_holds_child": "Vertex AI is not configured (CLINICAL_SKILLS_VERTEX_PROJECT).",
        "tourniquet": 'Explained, but not seen done: explaining an action is not doing it. Seen: 3 of 3 inspections: not performed. Heard: "It must not be too tight."',
    }
    results = _results([_finding(key, "not_performed", reason) for key, reason in reasons.items()])
    assert {result.criterion.key: result.observed for result in results} == {
        "introduces_self": None,
        "parent_holds_child": None,
        "tourniquet": 'Explained, but not seen done: explaining an action is not doing it. Heard: "It must not be too tight."',
    }


# --- The rules --------------------------------------------------------------------------------


def test_the_rules_tip_is_the_rubric_line_then_what_good_looks_like() -> None:
    by_key = {result.criterion.key: result for result in _results()}
    assert rules_tip(by_key["sharps_into_sharps_bin"]) == "The sharps bin was not in view. What good looks like: The needle goes straight into the sharps bin."
    assert rules_tip(by_key["introduces_self"]) == "Introduce yourself to the parent and the child. What good looks like: The student says their name and role to the parent."
    # Explaining: what must be explained, since a mannequin cannot show it.
    assert rules_tip(by_key["parent_holds_child"]) == (
        "This could not be checked in the video: Parent holds child. What good looks like: The student explains that the parent can hold the child on their lap."
    )
    # Doing and explaining: what must be seen, then what must be explained.
    assert rules_tip(by_key["tourniquet"]) == (
        "Not done: Tourniquet. What good looks like: A tourniquet is tied 5 to 10 cm above the chosen site. The student explains that the tourniquet must not stop the arterial pulse."
    )
    # A measured item: its title states the target.
    bls = load_bundled_rubric("bls-adult-mannequin.v1")
    rate = item_results(bls, [], {"compression_rate": Outcome.NOT_PERFORMED})
    assert rules_tip(rate[0]) == "Aim for 100 to 120 compressions per minute; a metronome or a song at that tempo helps. What good looks like: Compression rate 100 to 120 per minute."


def test_the_rules_summary_counts_and_names_the_critical_items() -> None:
    assert rules_summary(_results()) == (
        "You showed 2 of the 6 checklist items. Start with the critical item: Sharps into sharps bin. "
        "2 items were not shown and 2 items could not be checked in the recording. Each tip says how to get it right next time."
    )
    everything = item_results(RUBRIC, [], dict.fromkeys(KEYS, Outcome.PERFORMED))
    assert rules_summary(everything) == "You showed all 6 checklist items. Keep up this standard."
    nothing = item_results(RUBRIC, [], {"hand_hygiene": Outcome.NOT_PERFORMED})
    assert rules_summary(nothing) == "None of the checklist items was shown this time. Start with the critical item: Hand hygiene. 1 item was not shown. Each tip says how to get it right next time."
    assert rules_summary([]) == "No checklist item has an outcome yet, so there is no feedback to give."

    bls = load_bundled_rubric("bls-adult-mannequin.v1")
    missed = item_results(bls, [], {criterion.key: Outcome.NOT_PERFORMED for criterion in bls.criteria})
    assert "Start with the critical items: Taps both shoulders and shouts to check for a response; Calls for help and an AED; Checks for normal breathing and 5 more." in rules_summary(missed)


def test_without_a_model_or_an_outcome_the_rules_write_the_draft() -> None:
    draft = _draft(None)
    assert draft == rules_draft(_results())
    assert (draft.generated_by, draft.model, draft.prompt_version) == ("rules", None, "feedback-draft/v1")
    assert [tip.criterion_key for tip in draft.tips] == ["sharps_into_sharps_bin", "introduces_self", "parent_holds_child", "tourniquet"]

    language = FakeLanguage(_answer())
    empty = _draft(language, findings=[])
    assert (empty.tips, empty.generated_by) == ((), "rules")
    assert language.calls == []  # nothing to write about, so the model is not asked


# --- The model's answer -----------------------------------------------------------------------


def test_the_merge_drops_unknown_keys_and_fills_missing_ones_from_the_rules() -> None:
    answer = {
        "summary": f"  {SUMMARY}\n",
        "tips": [
            {"criterionKey": "tourniquet", "text": TIPS["tourniquet"]},
            {"criterionKey": "not_in_the_rubric", "text": "Do the thing nobody asked about."},
            {"criterionKey": "hand_hygiene", "text": "Well done on your hand hygiene."},  # performed: no tip was asked for
            {"criterionKey": " introduces_self ", "text": TIPS["introduces_self"]},
            {"criterionKey": "tourniquet", "text": "A second tip for the same item."},
        ],
    }
    usages: list[UsageRecord] = []
    draft = _draft(FakeLanguage(answer), usages=usages)
    by_key = {result.criterion.key: result for result in _results()}
    assert (draft.generated_by, draft.model, draft.prompt_version) == ("model", "vertex:fake-language", "feedback-draft/v1")
    assert draft.summary == SUMMARY
    assert [(tip.criterion_key, tip.text) for tip in draft.tips] == [
        ("sharps_into_sharps_bin", rules_tip(by_key["sharps_into_sharps_bin"])),
        ("introduces_self", TIPS["introduces_self"]),
        ("parent_holds_child", rules_tip(by_key["parent_holds_child"])),
        ("tourniquet", TIPS["tourniquet"]),
    ]
    assert [usage.stage for usage in usages] == ["feedback_draft"]


@pytest.mark.parametrize(
    "text",
    [
        "The AI could not see the sharps bin; keep it in view next time.",
        "The video analysis missed this step; keep the sharps bin in view.",
        "It was seen in 2 of 3 inspections only; keep the sharps bin in view.",
        "Wait 30 seconds, then drop the needle into the sharps bin.",  # a number the rubric does not have
        "At 00:47 the bin was out of view; keep it in the frame.",  # a time
        " ".join(["Keep the sharps bin in view."] * 15),  # far longer than asked
        "   ",
    ],
)
def test_a_tip_off_the_brief_is_written_by_the_rules(text: str) -> None:
    draft = _draft(FakeLanguage(_answer({**TIPS, "sharps_into_sharps_bin": text})))
    tips = {tip.criterion_key: tip.text for tip in draft.tips}
    sharps = next(result for result in _results() if result.criterion.key == "sharps_into_sharps_bin")
    assert tips["sharps_into_sharps_bin"] == rules_tip(sharps)
    assert tips["introduces_self"] == TIPS["introduces_self"]
    assert draft.generated_by == "model"


def test_numbers_the_rubric_has_may_be_used_and_others_may_not() -> None:
    grounded = "Tie the tourniquet 5 to 10 cm above the site, and explain aloud that it must not stop the pulse."
    draft = _draft(FakeLanguage(_answer({**TIPS, "tourniquet": grounded})))
    assert {tip.criterion_key: tip.text for tip in draft.tips}["tourniquet"] == grounded

    invented = "Tie the tourniquet 7 cm above the site, and explain aloud that it must not stop the pulse."
    draft = _draft(FakeLanguage(_answer({**TIPS, "tourniquet": invented})))
    tourniquet = next(result for result in _results() if result.criterion.key == "tourniquet")
    assert {tip.criterion_key: tip.text for tip in draft.tips}["tourniquet"] == rules_tip(tourniquet)


def test_a_summary_off_the_brief_is_written_by_the_rules() -> None:
    draft = _draft(FakeLanguage(_answer(summary="The AI model was confident that you showed 5 of the 6 items.")))
    assert draft.summary == rules_summary(_results())
    assert [tip.text for tip in draft.tips] == list(TIPS.values())
    assert draft.generated_by == "model"


def test_an_answer_with_nothing_usable_is_replaced_by_the_rules() -> None:
    draft = _draft(FakeLanguage(_answer({"not_in_the_rubric": "Unknown."}, summary="")))
    assert draft == rules_draft(_results())


@pytest.mark.parametrize(
    "error",
    [
        ModelCallError("Gemini feedback_draft failed: 503 UNAVAILABLE", unavailable=True),
        ModelCallError("The model returned output that does not match FeedbackDraftAnswer."),
        RuntimeError("boom"),
    ],
)
def test_a_failed_call_falls_back_to_the_rules(error: Exception) -> None:
    usages: list[UsageRecord] = []
    assert _draft(FakeLanguage(error=error), usages=usages) == rules_draft(_results())
    assert usages == []


def test_a_slow_call_falls_back_to_the_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(feedback_draft, "FEEDBACK_DRAFT_TIMEOUT_S", 0.01)
    assert _draft(FakeLanguage(_answer(), delay_s=1.0)) == rules_draft(_results())


# --- The prompt -------------------------------------------------------------------------------


def test_the_prompt_frames_the_skill_lab_and_states_the_grounding_rules() -> None:
    language = FakeLanguage(_answer())
    context = FeedbackContext(session_title="Paediatric procedures, week 3", competencies=["PE 24.15", " "])
    _draft(language, outcomes={"hand_hygiene": Outcome.NOT_PERFORMED}, context=context)
    stage, system, prompt = language.calls[0]

    assert FEEDBACK_DRAFT_VERSION == "feedback-draft/v1"
    assert (stage, system) == ("feedback_draft", FEEDBACK_DRAFT_SYSTEM)
    assert "in a skill lab, on a mannequin standing in for the patient, with an examiner watching" in system
    assert "never invent what the student did" in system
    assert "A student practised: Paediatric IV cannulation.\n" in prompt
    assert f"The scenario: {SCENARIO}.\n" in prompt
    assert "The session: Paediatric procedures, week 3.\nCompetencies: PE 24.15.\n" in prompt
    assert "there may be no real patient or parent" in prompt
    assert "Explaining shows knowledge and doing shows skill: explaining an action is not doing it." in prompt
    for rule in (
        "Use only the checklist and the results above. Never invent observations, times, doses or numbers that are not in them.",
        "Never mention AI, models, runs, confidence or the video analysis",
        "Never contradict an item's outcome",
        "with that criterionKey, and no other tips",
        "one tip of at most 45 words, to the student ('you'), in plain English, kind and specific, without blame",
        "When changedByFaculty is true, write only from what the checklist asks for.",
        "For a critical item, add one short clause on why it matters for the safety of the patient or of staff.",
        "keep your hands and the step in the camera's view, or say it aloud",
        "it must be done, and explaining it alone does not count",
        "explain aloud the part a mannequin cannot show",
        "When done is true and explained is false, the fix is to explain it. When explained is true and done is false, the fix is to actually do it.",
        "summary: 2 to 4 sentences to the student. Name 1 or 2 things they did well",
        "If there is nothing to improve, say so and encourage them to keep this standard.",
    ):
        assert rule in prompt

    items = [json.loads(line) for line in prompt.splitlines() if line.startswith("{")]
    assert [item["criterionKey"] for item in items] == ["hand_hygiene", "sharps_into_sharps_bin", "introduces_self", "parent_holds_child", "tourniquet"]
    assert items[0]["changedByFaculty"] is True
    assert HYGIENE_REASON not in prompt  # the AI's reason for an outcome faculty changed
    # An item shown by explaining is described only by what must be explained: a mannequin cannot show it.
    assert ("question" in items[3], items[3]["say"]) == (False, "The student explains that the parent can hold the child on their lap.")
    assert (items[4]["observed"], items[4]["done"], items[4]["explained"]) == (TOURNIQUET_REASON, True, False)
    assert "The items the student did, most important first:\n- Inserts cannula\n" in prompt


def test_the_prompt_says_when_there_is_nothing_to_improve() -> None:
    language = FakeLanguage(_answer({}, summary="You did every item well, including your hand hygiene. Keep up this standard."))
    draft = _draft(language, outcomes=dict.fromkeys(KEYS, Outcome.PERFORMED))
    assert (draft.tips, draft.generated_by) == ((), "model")
    prompt = language.calls[0][2]
    assert "none: the student did every item" in prompt
    assert "- Hand hygiene (critical)\n- Sharps into sharps bin (critical)\n- Introduces self\n" in prompt


# --- The endpoint -----------------------------------------------------------------------------


URL = "/api/v1/clinical-skills/feedback/draft"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, FastAPI]:
    """The endpoint with a fake model; model usage goes to ``app.state.usages`` instead of the usage log."""
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    app.dependency_overrides[api.get_feedback_language_model] = lambda: FakeLanguage(_answer())
    app.state.usages = []

    async def record(usage: UsageRecord) -> None:
        app.state.usages.append(usage)

    monkeypatch.setattr(api, "log_model_usage", record)
    return TestClient(app), app


def _body(**fields: Any) -> dict[str, Any]:
    return {
        "rubric": RUBRIC_JSON,
        "findings": FINDINGS,
        "outcomes": {"hand_hygiene": "performed"},
        "context": {"sessionTitle": "Paediatric procedures, week 3", "competencies": ["PE 24.15"]},
        **fields,
    }


def test_endpoint_returns_the_models_draft(client: tuple[TestClient, FastAPI]) -> None:
    http, app = client
    response = http.post(URL, json=_body())
    assert response.status_code == 200, response.text
    assert response.json() == {
        "summary": SUMMARY,
        "items": [{"criterionKey": key, "text": TIPS[key]} for key in ("sharps_into_sharps_bin", "introduces_self", "parent_holds_child", "tourniquet")],
        "generatedBy": "model",
        "model": "vertex:fake-language",
        "promptVersion": "feedback-draft/v1",
    }
    assert [usage.stage for usage in app.state.usages] == ["feedback_draft"]

    # outcomes and context may be left out, and shownBy, done and explained may be missing or null.
    findings = [_finding("tourniquet", "not_performed", TOURNIQUET_REASON), _finding("introduces_self", "not_performed", shownBy=None, done=None, explained=None)]
    bare = http.post(URL, json={"rubric": RUBRIC_JSON, "findings": findings})
    assert bare.status_code == 200, bare.text
    assert [item["criterionKey"] for item in bare.json()["items"]] == ["introduces_self", "tourniquet"]


def test_endpoint_falls_back_to_the_rules_when_the_model_fails(client: tuple[TestClient, FastAPI]) -> None:
    http, app = client
    app.dependency_overrides[api.get_feedback_language_model] = lambda: FakeLanguage(error=ModelCallError("Gemini feedback_draft failed: 429 RESOURCE_EXHAUSTED", unavailable=True))
    response = http.post(URL, json=_body())
    assert response.status_code == 200, response.text
    body = response.json()
    expected = rules_draft(_results(outcomes={"hand_hygiene": Outcome.PERFORMED}))
    assert (body["generatedBy"], body["model"], body["promptVersion"]) == ("rules", None, "feedback-draft/v1")
    assert body["summary"] == expected.summary
    assert body["items"] == [{"criterionKey": tip.criterion_key, "text": tip.text} for tip in expected.tips]
    assert app.state.usages == []


def test_endpoint_without_a_language_model_uses_the_rules(client: tuple[TestClient, FastAPI]) -> None:
    http, app = client
    del app.dependency_overrides[api.get_feedback_language_model]
    app.dependency_overrides[api.get_clinical_skills_config] = lambda: ClinicalSkillsConfig(vision=ModelChoice.parse("none"))
    response = http.post(URL, json=_body())
    assert response.status_code == 200, response.text
    assert (response.json()["generatedBy"], response.json()["model"]) == ("rules", None)


def test_feedback_drafts_use_the_checklist_model() -> None:
    language = api.get_feedback_language_model(ClinicalSkillsConfig(google_api_key="test-key"))
    assert language is not None
    assert language.name == "google:gemini-3.5-flash"
    assert api.get_feedback_language_model(ClinicalSkillsConfig(vision=ModelChoice.parse("none"))) is None


def test_endpoint_refuses_an_invalid_rubric_with_a_plain_message(client: tuple[TestClient, FastAPI]) -> None:
    http, app = client
    response = http.post(URL, json=_body(rubric={**RUBRIC_JSON, "criteria": []}))
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, str)
    assert detail.startswith("The rubric is not valid: criteria: ")
    steps = http.post(URL, json=_body(rubric={**RUBRIC_JSON, "steps": [*RUBRIC_JSON["steps"], RUBRIC_JSON["steps"][0]]}))
    assert steps.json()["detail"] == "The rubric is not valid: rubric: Step keys must be unique."
    assert app.state.usages == []

    too_many = http.post(URL, json=_body(findings=[_finding("tourniquet", "performed")] * (MAX_FEEDBACK_FINDINGS + 1)))
    assert too_many.status_code == 422
    assert http.post(URL, json=_body(findings=[_finding("tourniquet", "done")])).status_code == 422
    assert http.post(URL, json=_body(outcomes={"tourniquet": "done"})).status_code == 422
