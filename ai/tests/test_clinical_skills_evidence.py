"""The questions faculty ask of each AI judgement, the order rules, and speech in Indian languages."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from skillvideo_ai.fusion import (
    VIEW_FULL,
    VIEW_NONE,
    VIEW_PARTIAL,
    FusionInputs,
    Observation,
    StepFinding,
    Utterance,
    fuse,
    fuse_criterion,
    normalise_text,
    phrase_in,
)
from skillvideo_ai.rubric import Outcome, Rubric, load_bundled_rubric

BLS = load_bundled_rubric("bls-adult-mannequin.v1")
STEPS = {
    "scene_safety": StepFinding("scene_safety", "found", 0.0, 4.0),
    "responsiveness": StepFinding("responsiveness", "found", 4.0, 9.0),
    "call_for_help": StepFinding("call_for_help", "found", 9.0, 13.0),
    "breathing_check": StepFinding("breathing_check", "found", 13.0, 20.0),
    "compressions": StepFinding("compressions", "found", 20.0, 60.0),
    "rescue_breaths": StepFinding("rescue_breaths", "found", 60.0, 70.0),
    "aed": StepFinding("aed", "found", 70.0, 90.0),
}


def _inputs(rubric: Rubric = BLS, **kwargs: object) -> FusionInputs:
    data: dict[str, object] = {"rubric": rubric, "duration_s": 100.0, "steps": dict(STEPS)}
    data.update(kwargs)
    return FusionInputs(**data)  # type: ignore[arg-type]


def _runs(*seen: dict[str, tuple[str, float, float, str | None]]) -> list[dict[str, Observation]]:
    """One inspection run per argument: criterion -> (status, start, end, view)."""
    return [{key: Observation(key, status, start, end, f"{key} {status}", view) for key, (status, start, end, view) in run.items()} for run in seen]


def _with_order(after: dict[str, list[str]]) -> Rubric:
    document = BLS.model_dump(mode="json", by_alias=True)
    for criterion in document["criteria"]:
        if criterion["key"] in after:
            criterion["after"] = after[criterion["key"]]
    return Rubric.model_validate(document)


# --- The evidence check ----------------------------------------------------------------------


def test_clear_agreeing_looks_in_full_view_are_enough() -> None:
    seen = ("performed", 14.0, 18.0, "clear")
    finding = fuse_criterion(BLS.criterion("breathing_checked"), _inputs(runs=_runs(*[{"breathing_checked": seen}] * 3)))
    check = finding.check
    assert check is not None
    assert finding.view == VIEW_FULL
    assert check.sufficient
    assert check.contradictions == ()
    assert check.gaps == ()
    assert check.observed == "Breathing_checked performed."
    # Breathing is a critical step, so a faculty member still confirms it.
    assert check.needs_faculty
    assert check.faculty_reasons == ("Critical step: confirm the outcome yourself.",)


def test_a_non_critical_item_seen_clearly_needs_no_faculty() -> None:
    seen = ("performed", 25.0, 30.0, "clear")
    finding = fuse_criterion(BLS.criterion("arm_position"), _inputs(runs=_runs(*[{"arm_position": seen}] * 3)))
    assert finding.check is not None
    assert finding.check.sufficient
    assert not finding.check.needs_faculty
    assert finding.to_dict()["check"]["needsFaculty"] is False


def test_looks_that_disagree_are_contradicting_evidence() -> None:
    done, not_done = ("performed", 25.0, 30.0, "clear"), ("not_performed", 25.0, 30.0, "clear")
    finding = fuse_criterion(BLS.criterion("arm_position"), _inputs(runs=_runs({"arm_position": done}, {"arm_position": not_done}, {"arm_position": done})))
    check = finding.check
    assert check is not None
    assert check.contradictions == ("The 3 separate looks at this step did not agree: 2 saw it done, 1 found it not done.",)
    assert not check.sufficient
    assert check.needs_faculty
    assert "Some of the evidence points the other way." in check.faculty_reasons


def test_an_action_partly_out_of_view_is_not_enough() -> None:
    seen = ("performed", 25.0, 30.0, "partial")
    finding = fuse_criterion(BLS.criterion("arm_position"), _inputs(runs=_runs(*[{"arm_position": seen}] * 3)))
    assert finding.outcome is Outcome.PERFORMED
    assert finding.view == VIEW_PARTIAL
    assert finding.check is not None
    assert finding.check.gaps == ("Part of the action was out of view.",)
    assert not finding.check.sufficient
    assert finding.check.faculty_reasons == ("The evidence is not enough to be sure.",)


def test_a_step_the_camera_did_not_show_was_not_in_view() -> None:
    steps = dict(STEPS) | {"compressions": StepFinding("compressions", "not_visible")}
    finding = fuse_criterion(BLS.criterion("arm_position"), _inputs(steps=steps))
    assert finding.outcome is Outcome.NOT_ASSESSABLE
    assert finding.view == VIEW_NONE
    assert finding.check is not None
    assert finding.check.gaps == ("The camera did not show this step.", "The action was not in view.")


def test_most_looks_unable_to_see_means_not_in_view() -> None:
    hidden = ("cannot_see", None, None, None)
    finding = fuse_criterion(BLS.criterion("arm_position"), _inputs(runs=_runs(*[{"arm_position": hidden}] * 3)))  # type: ignore[arg-type]
    assert finding.outcome is Outcome.NOT_ASSESSABLE
    assert finding.view == VIEW_NONE


def test_a_model_that_does_not_say_how_well_it_saw_leaves_the_view_open() -> None:
    seen = ("performed", 25.0, 30.0, None)
    finding = fuse_criterion(BLS.criterion("arm_position"), _inputs(runs=_runs(*[{"arm_position": seen}] * 3)))
    assert finding.view is None
    assert "view" not in finding.to_dict()
    assert finding.check is not None
    assert finding.check.sufficient


def test_words_said_are_quoted_as_observed() -> None:
    lines = [Utterance(10.0, 11.5, "Madad karo, call 108", "learner", english="Help, call 108")]
    finding = fuse_criterion(BLS.criterion("help_called"), _inputs(utterances=lines))
    assert finding.check is not None
    assert finding.check.observed == 'Said: "Madad karo, call 108" (Help, call 108).'
    assert finding.reason == 'Heard "Madad karo, call 108" (Help, call 108).'
    assert finding.to_dict()["evidence"][0]["english"] == "Help, call 108"


def test_an_uncertain_speaker_is_a_gap() -> None:
    lines = [Utterance(10.0, 11.5, "Help!", "unknown")]
    finding = fuse_criterion(BLS.criterion("help_called"), _inputs(utterances=lines, speaker_attribution="content"))
    assert finding.check is not None
    assert "It is not certain the student was the one who said it." in finding.check.gaps
    assert not finding.check.sufficient


# --- Order -----------------------------------------------------------------------------------


def test_an_item_done_before_the_one_that_should_come_first_is_out_of_order() -> None:
    rubric = _with_order({"arm_position": ["hand_position"]})
    runs = _runs(*[{"hand_position": ("performed", 40.0, 45.0, "clear"), "arm_position": ("performed", 25.0, 30.0, "clear")}] * 3)
    findings = {f.criterion_key: f for f in fuse(_inputs(rubric, runs=runs))}
    arm = findings["arm_position"]
    assert arm.order is not None
    assert arm.order.status == "out_of_order"
    assert arm.order.done_before == ("hand_position",)
    assert arm.order.note == 'Done at 00:25, before "Hands on the centre of the chest, lower half of the sternum" (00:40), which should come first.'
    assert "out_of_order" in arm.flags
    assert arm.outcome is Outcome.PERFORMED  # the order is reported; the item itself was still done
    assert arm.check is not None
    assert "Done out of order." in arm.check.faculty_reasons
    assert arm.to_dict()["order"]["status"] == "out_of_order"
    assert findings["hand_position"].order is None


def test_items_in_the_right_order_are_in_order() -> None:
    rubric = _with_order({"arm_position": ["hand_position"]})
    runs = _runs(*[{"hand_position": ("performed", 22.0, 24.0, "clear"), "arm_position": ("performed", 25.0, 30.0, "clear")}] * 3)
    arm = {f.criterion_key: f for f in fuse(_inputs(rubric, runs=runs))}["arm_position"]
    assert arm.order is not None
    assert arm.order.status == "in_order"
    assert "out_of_order" not in arm.flags
    assert arm.check is not None
    assert not arm.check.needs_faculty


def test_actions_moments_apart_are_not_out_of_order() -> None:
    rubric = _with_order({"arm_position": ["hand_position"]})
    runs = _runs(*[{"hand_position": ("performed", 26.0, 28.0, "clear"), "arm_position": ("performed", 25.0, 30.0, "clear")}] * 3)
    arm = {f.criterion_key: f for f in fuse(_inputs(rubric, runs=runs))}["arm_position"]
    assert arm.order is not None
    assert arm.order.status == "in_order"


def test_the_order_cannot_be_checked_when_an_item_before_was_not_seen_done() -> None:
    rubric = _with_order({"arm_position": ["hand_position"]})
    runs = _runs(*[{"hand_position": ("not_performed", 22.0, 24.0, "clear"), "arm_position": ("performed", 25.0, 30.0, "clear")}] * 3)
    arm = {f.criterion_key: f for f in fuse(_inputs(rubric, runs=runs))}["arm_position"]
    assert arm.order is not None
    assert arm.order.status == "unknown"
    assert "was not seen done" in arm.order.note


def test_rubric_order_rules_are_checked() -> None:
    with pytest.raises(ValidationError, match="not in the rubric"):
        _with_order({"arm_position": ["no_such_item"]})
    with pytest.raises(ValidationError, match="after itself"):
        _with_order({"arm_position": ["arm_position"]})
    with pytest.raises(ValidationError, match="circle"):
        _with_order({"arm_position": ["hand_position"], "hand_position": ["arm_position"]})


def test_an_empty_order_keeps_the_rubric_hash() -> None:
    assert _with_order({"arm_position": []}).content_hash() == BLS.content_hash()
    assert _with_order({"arm_position": ["hand_position"]}).content_hash() != BLS.content_hash()


# --- Speech in Indian languages --------------------------------------------------------------


def test_words_in_any_script_keep_their_vowel_signs() -> None:
    assert normalise_text("मदद करो!") == "मदद करो"
    assert normalise_text("ಸಹಾಯ ಮಾಡಿ, please") == "ಸಹಾಯ ಮಾಡಿ please"
    assert phrase_in("अरे, मदद करो जल्दी", "मदद करो")
    assert not phrase_in("मददगार", "मदद")
    assert phrase_in("Café, help!", "cafe") is False  # accents are letters, not separators
    assert phrase_in("HELP! Madad karo", "madad karo")


def test_a_phrase_matches_the_english_meaning_of_a_line() -> None:
    lines = [Utterance(10.0, 11.5, "मदद के लिए बुलाओ", "learner", english="Call for help")]
    finding = fuse_criterion(BLS.criterion("help_called"), _inputs(utterances=lines))
    assert finding.outcome is Outcome.PERFORMED
    assert finding.evidence[0].note == "मदद के लिए बुलाओ"
