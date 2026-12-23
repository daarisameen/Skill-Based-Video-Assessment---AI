"""Rubric contract and the fusion rules that turn observations into outcomes."""

from __future__ import annotations

import copy
import json

import pytest
from pydantic import ValidationError

from skillvideo_ai.checklist import ChecklistDraft, build_rubric
from skillvideo_ai.fusion import (
    FusionInputs,
    Observation,
    StepFinding,
    Utterance,
    fuse,
    fuse_criterion,
    phrase_in,
)
from skillvideo_ai.rubric import RUBRICS_DIR, MatSpec, Outcome, Rubric, ShownBy, load_bundled_rubric
from skillvideo_ai.signals.compression import analyse_compression_times
from skillvideo_ai.signals.qcpr import QcprRecord, summarise_qcpr

BLS = load_bundled_rubric("bls-adult-mannequin.v1")


def _raw() -> dict:
    return json.loads((RUBRICS_DIR / "bls-adult-mannequin.v1.json").read_text(encoding="utf-8"))


# --- Rubric -----------------------------------------------------------------------------------


def test_bundled_rubric_is_valid_and_hashable() -> None:
    assert BLS.reference == "bls-adult-mannequin@v1"
    assert len(BLS.content_hash()) == 64
    assert BLS.content_hash() == Rubric.model_validate(_raw()).content_hash()
    assert {c.key for c in BLS.criteria if c.critical} >= {"help_called", "compression_rate", "aed_pads_placed"}


def test_hash_changes_with_content() -> None:
    raw = _raw()
    raw["criteria"][0]["feedback"]["performed"] = "Changed line for the test."
    assert Rubric.model_validate(raw).content_hash() != BLS.content_hash()


def test_seen_criterion_needs_a_visual_check() -> None:
    raw = _raw()
    seen = next(c for c in raw["criteria"] if c["evidence"] == "seen")
    seen.pop("visual")
    with pytest.raises(ValidationError, match="visual check is required"):
        Rubric.model_validate(raw)


def test_unknown_step_is_rejected() -> None:
    raw = _raw()
    raw["criteria"][0]["stepKey"] = "not_a_step"
    with pytest.raises(ValidationError, match="unknown steps"):
        Rubric.model_validate(raw)


def test_duplicate_keys_and_bad_keys_are_rejected() -> None:
    raw = _raw()
    raw["criteria"].append(copy.deepcopy(raw["criteria"][0]))
    with pytest.raises(ValidationError, match="unique"):
        Rubric.model_validate(raw)
    raw = _raw()
    raw["steps"][0]["key"] = "Bad Key"
    with pytest.raises(ValidationError):
        Rubric.model_validate(raw)


def test_unknown_fields_are_rejected() -> None:
    raw = _raw()
    raw["criteria"][0]["autoPass"] = True
    with pytest.raises(ValidationError):
        Rubric.model_validate(raw)


def test_zone_measure_needs_a_mat_zone() -> None:
    raw = _raw()
    raw["criteria"].append(
        {
            "key": "stayed_in_field",
            "stepKey": "aed",
            "title": "Stayed in the field",
            "evidence": "measured",
            "measure": {"signal": "zone_exits", "max": 0, "zone": "sterile"},
            "feedback": {"performed": "Good.", "notPerformed": "Stay in.", "notAssessable": "Not seen."},
        }
    )
    with pytest.raises(ValidationError, match="does not define"):
        Rubric.model_validate(raw)


@pytest.mark.parametrize("keys", [("tl", "tr", "br", "bl"), ("0", "1", "2", "50"), ("0", "1", "2", "-3"), ("0", "1", "2", "02")])
def test_mat_markers_must_be_distinct_aruco_ids(keys: tuple[str, ...]) -> None:
    centres = dict(zip(keys, [(5.0, 5.0), (65.0, 5.0), (65.0, 45.0), (5.0, 45.0)], strict=True))
    with pytest.raises(ValidationError, match="ArUco id"):
        MatSpec(width_cm=70, height_cm=50, marker_centres_cm=centres, zones={})


# --- Helpers ----------------------------------------------------------------------------------


def _steps(**overrides: StepFinding) -> dict[str, StepFinding]:
    found = {
        "scene_safety": StepFinding("scene_safety", "found", 0.0, 4.0),
        "responsiveness": StepFinding("responsiveness", "found", 4.0, 9.0),
        "call_for_help": StepFinding("call_for_help", "found", 9.0, 13.0),
        "breathing_check": StepFinding("breathing_check", "found", 13.0, 20.0),
        "compressions": StepFinding("compressions", "found", 20.0, 60.0),
        "rescue_breaths": StepFinding("rescue_breaths", "found", 60.0, 70.0),
        "aed": StepFinding("aed", "found", 70.0, 90.0),
    }
    found.update(overrides)
    return found


def _inputs(**kwargs: object) -> FusionInputs:
    data = {"rubric": BLS, "duration_s": 100.0, "steps": _steps(), "clip_bounds": {"breathing_check": (11.0, 22.0), "aed": (68.0, 92.0), "responsiveness": (2.0, 11.0)}}
    data.update(kwargs)
    return FusionInputs(**data)  # type: ignore[arg-type]


def _run(key: str, status: str, start: float | None = 14.0, end: float | None = 18.0) -> dict[str, Observation]:
    return {key: Observation(key, status, start, end, "seen")}


# --- Seen -------------------------------------------------------------------------------------


def test_seen_majority_with_evidence() -> None:
    runs = [_run("breathing_checked", "performed"), _run("breathing_checked", "performed"), _run("breathing_checked", "performed")]
    finding = fuse_criterion(BLS.criterion("breathing_checked"), _inputs(runs=runs))
    assert finding.outcome is Outcome.PERFORMED
    assert not finding.uncertain
    assert finding.evidence[0].start_s == 14.0
    assert finding.runs == ("performed", "performed", "performed")


def test_runs_that_disagree_make_it_uncertain() -> None:
    runs = [_run("breathing_checked", "performed"), _run("breathing_checked", "not_performed"), _run("breathing_checked", "performed")]
    finding = fuse_criterion(BLS.criterion("breathing_checked"), _inputs(runs=runs))
    assert finding.outcome is Outcome.PERFORMED
    assert finding.uncertain
    assert "runs_disagree" in finding.flags
    assert finding.reason == "2 of 3 inspections: performed; 1 found it not done."


def test_runs_that_agree_give_a_plain_reason() -> None:
    runs = [_run("breathing_checked", "not_performed")] * 3
    finding = fuse_criterion(BLS.criterion("breathing_checked"), _inputs(runs=runs))
    assert finding.outcome is Outcome.NOT_PERFORMED
    assert finding.reason == "3 of 3 inspections: not performed."


def test_no_majority_is_not_assessable() -> None:
    runs = [_run("breathing_checked", "performed"), _run("breathing_checked", "not_performed"), _run("breathing_checked", "cannot_see")]
    finding = fuse_criterion(BLS.criterion("breathing_checked"), _inputs(runs=runs))
    assert finding.outcome is Outcome.NOT_ASSESSABLE
    assert finding.uncertain
    assert finding.reason == "The inspections did not agree: 1 saw it done, 1 found it not done, 1 could not tell."


def test_performed_without_an_interval_is_not_credited() -> None:
    runs = [_run("breathing_checked", "performed", None, None)] * 3
    finding = fuse_criterion(BLS.criterion("breathing_checked"), _inputs(runs=runs))
    assert finding.outcome is Outcome.NOT_ASSESSABLE
    assert "no_evidence_interval" in finding.flags


@pytest.mark.parametrize(("start", "end"), [(12.0, 12.0), (12.001, 12.004)])
def test_zero_length_interval_is_not_credited(start: float, end: float) -> None:
    runs = [_run("breathing_checked", "performed", start, end)] * 3
    finding = fuse_criterion(BLS.criterion("breathing_checked"), _inputs(runs=runs))
    assert finding.outcome is Outcome.NOT_ASSESSABLE
    assert "no_evidence_interval" in finding.flags
    assert finding.evidence == ()


def test_interval_outside_the_clip_is_not_credited() -> None:
    runs = [_run("breathing_checked", "performed", 40.0, 45.0)] * 3
    finding = fuse_criterion(BLS.criterion("breathing_checked"), _inputs(runs=runs))
    assert finding.outcome is Outcome.NOT_ASSESSABLE


def test_absent_step_is_not_performed_and_critical() -> None:
    steps = _steps(breathing_check=StepFinding("breathing_check", "absent"))
    finding = fuse_criterion(BLS.criterion("breathing_checked"), _inputs(steps=steps))
    assert finding.outcome is Outcome.NOT_PERFORMED
    assert finding.uncertain
    assert "critical_not_performed" in finding.flags


@pytest.mark.parametrize(
    ("status", "outcome", "uncertain", "flags"),
    [
        # Seen when the whole recording was looked through, although pass A had not found the step: unsure.
        ("performed", Outcome.PERFORMED, True, ("step_rechecked",)),
        # Both passes agree it never happened.
        ("not_performed", Outcome.NOT_PERFORMED, False, ("step_rechecked", "critical_not_performed")),
    ],
)
def test_an_absent_step_looked_for_again_is_judged_from_those_inspections(status: str, outcome: Outcome, uncertain: bool, flags: tuple[str, ...]) -> None:  # noqa: FBT001
    steps = _steps(breathing_check=StepFinding("breathing_check", "absent"))
    runs = [_run("breathing_checked", status, 40.0, 45.0)] * 3
    finding = fuse_criterion(BLS.criterion("breathing_checked"), _inputs(steps=steps, runs=runs, rechecked_steps={"breathing_check"}, clip_bounds={"breathing_check": (0.0, 100.0)}))
    assert (finding.outcome, finding.uncertain, finding.flags) == (outcome, uncertain, flags)
    assert finding.reason == f"The step was not found at first, so the whole recording was inspected. 3 of 3 inspections: {status.replace('_', ' ')}."


def test_step_not_visible_is_not_assessable() -> None:
    steps = _steps(breathing_check=StepFinding("breathing_check", "not_visible"))
    assert fuse_criterion(BLS.criterion("breathing_checked"), _inputs(steps=steps)).outcome is Outcome.NOT_ASSESSABLE


def test_vision_unavailable_reason_is_kept() -> None:
    finding = fuse_criterion(BLS.criterion("breathing_checked"), _inputs(steps=None, vision_unavailable_reason="Not allowed for real students."))
    assert finding.outcome is Outcome.NOT_ASSESSABLE
    assert finding.reason == "Not allowed for real students."


# --- Heard ------------------------------------------------------------------------------------


def test_phrase_matching_uses_whole_words() -> None:
    assert phrase_in("Someone call 108, please!", "call 108")
    assert phrase_in("HELP! Madad karo", "help")
    assert not phrase_in("that was helpful", "help")


def test_learner_saying_it_counts() -> None:
    utterances = [Utterance(10.0, 11.5, "Help! Someone call an ambulance", "learner")]
    finding = fuse_criterion(BLS.criterion("help_called"), _inputs(utterances=utterances))
    assert finding.outcome is Outcome.PERFORMED
    assert not finding.uncertain
    assert finding.evidence[0].modality == "heard"
    assert finding.reason == 'Heard "Help! Someone call an ambulance".'


def test_instructor_prompt_never_counts_for_the_learner() -> None:
    utterances = [Utterance(10.0, 11.0, "Call for help now", "other")]
    finding = fuse_criterion(BLS.criterion("help_called"), _inputs(utterances=utterances))
    assert finding.outcome is Outcome.NOT_PERFORMED
    assert finding.uncertain
    assert "said_by_other_speaker" in finding.flags


@pytest.mark.parametrize(
    ("attribution", "why"),
    [
        ("none", "The recording has no separate microphone channel for the learner, so it is not certain the learner said it."),
        ("channel", "The microphone channels did not show clearly whether the learner said it."),
    ],
)
def test_unattributed_speech_counts_but_is_checked(attribution: str, why: str) -> None:
    utterances = [Utterance(10.0, 11.0, "help", "unknown")]
    finding = fuse_criterion(BLS.criterion("help_called"), _inputs(utterances=utterances, speaker_attribution=attribution))
    assert finding.outcome is Outcome.PERFORMED
    assert finding.uncertain
    assert "speaker_unattributed" in finding.flags
    assert finding.reason == f'Heard "help". {why}'


def test_speech_outside_the_step_is_flagged() -> None:
    utterances = [Utterance(80.0, 81.0, "help", "learner")]
    finding = fuse_criterion(BLS.criterion("help_called"), _inputs(utterances=utterances))
    assert finding.outcome is Outcome.PERFORMED
    assert finding.uncertain
    assert "outside_step_window" in finding.flags
    assert finding.reason == 'Heard "help". It was said outside the time of this step.'


def test_silence_and_missing_transcription() -> None:
    assert fuse_criterion(BLS.criterion("help_called"), _inputs(utterances=[])).outcome is Outcome.NOT_ASSESSABLE
    finding = fuse_criterion(BLS.criterion("help_called"), _inputs(utterances=None, speech_unavailable_reason="No sound."))
    assert finding.outcome is Outcome.NOT_ASSESSABLE
    assert "speech_unavailable" in finding.flags


# --- Both -------------------------------------------------------------------------------------


def test_both_with_all_needs_seen_and_heard() -> None:
    runs = [_run("aed_stand_clear", "performed", 80.0, 82.0)] * 3
    heard = [Utterance(80.0, 81.0, "Everyone stand clear!", "learner")]
    performed = fuse_criterion(BLS.criterion("aed_stand_clear"), _inputs(runs=runs, utterances=heard))
    assert performed.outcome is Outcome.PERFORMED
    assert {e.modality for e in performed.evidence} == {"seen", "heard"}
    assert not performed.uncertain
    assert performed.reason == 'Seen: 3 of 3 inspections: performed. Heard: Heard "Everyone stand clear!".'

    silent = fuse_criterion(BLS.criterion("aed_stand_clear"), _inputs(runs=runs, utterances=[Utterance(80.0, 81.0, "pads on", "learner")]))
    assert silent.outcome is Outcome.NOT_PERFORMED
    assert "seen_heard_conflict" in silent.flags
    assert silent.uncertain
    assert silent.reason.endswith("The learner did not say it. This item needs both the action and the words.")


def test_both_with_any_needs_one() -> None:
    heard = [Utterance(1.0, 2.0, "The scene is safe", "learner")]
    runs = [_run("scene_checked", "not_performed", 1.0, 3.0)] * 3
    finding = fuse_criterion(BLS.criterion("scene_checked"), _inputs(runs=runs, utterances=heard, clip_bounds={"scene_safety": (0.0, 6.0)}))
    assert finding.outcome is Outcome.PERFORMED
    assert "seen_heard_conflict" in finding.flags
    assert not finding.uncertain
    assert finding.reason.endswith("Either the action or the words is enough for this item.")


_SURE = [_run("scene_checked", "performed", 1.0, 3.0)] * 3
_UNSURE = [_run("scene_checked", "performed", 1.0, 3.0), _run("scene_checked", "not_performed", 1.0, 3.0), _run("scene_checked", "performed", 1.0, 3.0)]


@pytest.mark.parametrize(
    ("runs", "utterances", "uncertain"),
    [
        # Seen in every inspection; not said, or nothing said at all: seeing it is enough.
        (_SURE, [Utterance(1.0, 2.0, "Hello there", "learner")], False),
        (_SURE, [], False),
        # Seen in 2 of 3 inspections, and the learner said it: hearing it is enough.
        (_UNSURE, [Utterance(1.0, 2.0, "The scene is safe", "learner")], False),
        # Neither is sure on its own.
        (_UNSURE, [Utterance(1.0, 2.0, "The scene is safe", "unknown")], True),
        (_UNSURE, [Utterance(1.0, 2.0, "Hello there", "learner")], True),
    ],
)
def test_any_is_as_sure_as_the_surer_one_that_shows_it(runs: list[dict[str, Observation]], utterances: list[Utterance], uncertain: bool) -> None:  # noqa: FBT001
    finding = fuse_criterion(BLS.criterion("scene_checked"), _inputs(runs=runs, utterances=utterances, clip_bounds={"scene_safety": (0.0, 6.0)}))
    assert finding.outcome is Outcome.PERFORMED
    assert finding.uncertain is uncertain


# --- Measured ---------------------------------------------------------------------------------


def _compressions(rate_cpm: float, start: float = 20.0, count: int = 60, gap_after: int | None = None, gap_s: float = 0.0):
    interval = 60.0 / rate_cpm
    times, t = [], start
    for index in range(count):
        times.append(t)
        t += interval + (gap_s if gap_after is not None and index == gap_after else 0.0)
    return analyse_compression_times(times, source="video_motion")


def test_compression_rate_in_range() -> None:
    finding = fuse_criterion(BLS.criterion("compression_rate"), _inputs(compressions=_compressions(110)))
    assert finding.outcome is Outcome.PERFORMED
    assert finding.evidence
    assert finding.evidence[0].modality == "measured"


def test_compression_rate_too_slow_is_critical() -> None:
    finding = fuse_criterion(BLS.criterion("compression_rate"), _inputs(compressions=_compressions(85)))
    assert finding.outcome is Outcome.NOT_PERFORMED
    assert "critical_not_performed" in finding.flags


def test_long_pause_fails_minimal_interruptions() -> None:
    finding = fuse_criterion(BLS.criterion("minimal_interruptions"), _inputs(compressions=_compressions(110, gap_after=30, gap_s=12.0)))
    assert finding.outcome is Outcome.NOT_PERFORMED
    assert "12" in finding.reason or "pause" in finding.reason


def test_no_compressions_measured_is_not_assessable() -> None:
    finding = fuse_criterion(BLS.criterion("compression_rate"), _inputs(compressions=None))
    assert finding.outcome is Outcome.NOT_ASSESSABLE
    assert "not_measured" in finding.flags


def test_depth_and_recoil_need_qcpr() -> None:
    assert "needs_qcpr" in fuse_criterion(BLS.criterion("compression_depth"), _inputs()).flags
    records = [QcprRecord(time_s=20 + i * 0.55, depth_mm=54.0 if i % 4 else 45.0, recoil_complete=i % 10 != 0) for i in range(60)]
    qcpr = summarise_qcpr(records)
    depth = fuse_criterion(BLS.criterion("compression_depth"), _inputs(qcpr=qcpr))
    assert depth.outcome is Outcome.PERFORMED  # 75% in range, 70% needed
    recoil = fuse_criterion(BLS.criterion("chest_recoil"), _inputs(qcpr=qcpr))
    assert recoil.outcome is Outcome.PERFORMED  # 90% full recoil, 80% needed


def test_qcpr_takes_precedence_for_rate() -> None:
    records = [QcprRecord(time_s=20 + i * 0.75, depth_mm=55.0, recoil_complete=True) for i in range(60)]  # 80/min
    finding = fuse_criterion(BLS.criterion("compression_rate"), _inputs(compressions=_compressions(110), qcpr=summarise_qcpr(records)))
    assert finding.outcome is Outcome.NOT_PERFORMED
    assert "qcpr" in finding.reason


def test_step_duration_near_threshold_is_uncertain() -> None:
    steps = _steps(breathing_check=StepFinding("breathing_check", "found", 13.0, 22.5))
    finding = fuse_criterion(BLS.criterion("breathing_check_time"), _inputs(steps=steps))
    assert finding.outcome is Outcome.PERFORMED
    assert finding.uncertain
    assert "near_threshold" in finding.flags


def test_fuse_covers_every_criterion_in_order() -> None:
    findings = fuse(_inputs())
    assert [f.criterion_key for f in findings] == [c.key for c in BLS.criteria]
    payload = findings[0].to_dict()
    assert set(payload) == {"criterionKey", "outcome", "uncertain", "flags", "evidence", "runs", "reason", "check"}


# --- Skill-lab items: explaining is knowledge, doing is skill -----------------------------------

SKILL_LAB, _ = build_rubric(
    ChecklistDraft.model_validate(
        {
            "title": "Paediatric IV line",
            "scenario": "A 4-year-old child who needs IV fluids, with a parent present",
            "steps": [
                {
                    "title": "Preparation",
                    "items": [
                        {"text": "Explains procedure and obtains verbal consent", "shownBy": "saying", "phrases": ["is that okay"]},
                        {"text": "Applies local anaesthetic cream", "shownBy": "explaining", "phrases": ["numbing cream"]},
                    ],
                },
                {
                    "title": "Cannulation",
                    "items": [
                        {"text": "Places tourniquet without arterial occlusion", "shownBy": "doing_and_explaining", "phrases": ["not so tight"]},
                        {"text": "Disposes of sharps in the sharps bin", "shownBy": "doing", "critical": True},
                    ],
                },
            ],
        }
    ),
    "checklist-iv",
)
CONSENT, CREAM, TOURNIQUET, SHARPS = SKILL_LAB.criteria
LAB_LINES = [
    Utterance(2.0, 5.0, "Hi, I am Andrew, one of the doctors. I am going to put a small tube in James's hand, is that okay?", "learner"),
    Utterance(5.5, 6.0, "Yes, that's fine.", "other"),
    Utterance(8.0, 11.0, "Before that I would put some numbing cream on so it does not hurt.", "learner"),
    Utterance(20.0, 23.0, "The tourniquet goes on above the site.", "learner"),
    Utterance(40.0, 42.0, "The needle goes straight into the sharps bin.", "learner"),
]


def _lab(seen: dict[str, str] | None = None, said: dict[str, list[int]] | None = None, **kwargs: object) -> FusionInputs:
    """A skill-lab attempt: ``seen`` is what each of three inspections saw per criterion, ``said`` the matched lines."""
    runs = [{key: Observation(key, status, 21.0, 24.0, "seen") for key, status in (seen or {}).items()} for _ in range(3)]
    steps = {"preparation": StepFinding("preparation", "found", 0.0, 15.0), "cannulation": StepFinding("cannulation", "found", 15.0, 45.0)}
    data: dict[str, object] = {
        "rubric": SKILL_LAB,
        "duration_s": 50.0,
        "steps": steps,
        "runs": runs,
        "utterances": LAB_LINES,
        "speaker_attribution": "content",
        "speech_matches": {criterion.key: [] for criterion in SKILL_LAB.criteria} | (said or {}),
    }
    data.update(kwargs)
    return FusionInputs(**data)  # type: ignore[arg-type]


def test_explaining_an_action_is_not_doing_it() -> None:
    finding = fuse_criterion(SHARPS, _lab(seen={SHARPS.key: "not_performed"}, said={SHARPS.key: [4]}))
    assert (finding.outcome, finding.done, finding.explained) == (Outcome.NOT_PERFORMED, False, True)
    assert finding.flags == ("explained_not_done", "critical_not_performed")
    assert finding.reason.startswith("Explained, but not seen done: explaining an action is not doing it. Seen: 3 of 3 inspections: not performed.")
    assert [(e.modality, e.start_s) for e in finding.evidence] == [("seen", 21.0), ("heard", 40.0)]  # seen not done, and where they explained it


def test_an_action_seen_done_is_done_whether_or_not_it_was_explained() -> None:
    explained = fuse_criterion(SHARPS, _lab(seen={SHARPS.key: "performed"}, said={SHARPS.key: [4]}))
    assert (explained.outcome, explained.uncertain, explained.done, explained.explained) == (Outcome.PERFORMED, False, True, True)
    assert explained.reason.startswith("Done and explained.")
    assert explained.flags == ()
    silent = fuse_criterion(SHARPS, _lab(seen={SHARPS.key: "performed"}))
    assert (silent.outcome, silent.done, silent.explained) == (Outcome.PERFORMED, True, False)
    assert silent.reason == "Done. Seen: 3 of 3 inspections: performed."


def test_an_action_explained_but_out_of_view_is_left_open() -> None:
    finding = fuse_criterion(SHARPS, _lab(seen={SHARPS.key: "cannot_see"}, said={SHARPS.key: [4]}))
    assert (finding.outcome, finding.done, finding.explained) == (Outcome.NOT_ASSESSABLE, None, True)
    assert "explained_not_seen" in finding.flags
    assert finding.reason.startswith("Explained, but the video did not show whether it was done.")


def test_an_action_is_not_reported_as_unexplained_without_the_matching_answer() -> None:
    finding = fuse_criterion(SHARPS, _lab(seen={SHARPS.key: "performed"}, speech_matches=None))
    assert (finding.outcome, finding.done, finding.explained) == (Outcome.PERFORMED, True, None)


def test_what_a_mannequin_cannot_show_is_credited_when_explained() -> None:
    finding = fuse_criterion(CREAM, _lab(seen={CREAM.key: "not_performed"}, said={CREAM.key: [2]}))
    assert (finding.outcome, finding.uncertain, finding.done, finding.explained) == (Outcome.PERFORMED, False, False, True)
    assert finding.reason.startswith("Explained: a mannequin cannot show this, so explaining it counts.")
    assert finding.flags == ()  # the camera not seeing it is expected, so nothing to review
    assert [e.modality for e in finding.evidence] == ["heard"]
    assert finding.shown_by is ShownBy.EXPLAINING


def test_what_a_mannequin_cannot_show_is_not_performed_when_not_explained() -> None:
    no_cream = LAB_LINES[:2]  # nobody mentions the cream
    finding = fuse_criterion(CREAM, _lab(seen={CREAM.key: "not_performed"}, utterances=no_cream))
    assert (finding.outcome, finding.uncertain, finding.explained) == (Outcome.NOT_PERFORMED, False, False)
    assert finding.reason == "Not explained. Heard: The learner did not say it."
    unmatched = fuse_criterion(CREAM, _lab(seen={CREAM.key: "not_performed"}, utterances=no_cream, speech_matches=None, speech_matching_unavailable_reason="quota"))
    assert (unmatched.outcome, unmatched.uncertain, unmatched.explained) == (Outcome.NOT_ASSESSABLE, True, None)
    assert unmatched.reason.startswith("Whether it was explained could not be checked.")


def test_an_action_with_an_unshowable_part_needs_both() -> None:
    both = fuse_criterion(TOURNIQUET, _lab(seen={TOURNIQUET.key: "performed"}, said={TOURNIQUET.key: [3]}))
    assert (both.outcome, both.uncertain, both.done, both.explained) == (Outcome.PERFORMED, False, True, True)
    assert {e.modality for e in both.evidence} == {"seen", "heard"}

    unexplained = fuse_criterion(TOURNIQUET, _lab(seen={TOURNIQUET.key: "performed"}))
    assert (unexplained.outcome, unexplained.done, unexplained.explained) == (Outcome.NOT_PERFORMED, True, False)
    assert "done_not_explained" in unexplained.flags
    assert unexplained.reason.startswith("Done, but not explained")

    # A tourniquet from a review of real results: not explained, and not clearly shown.
    unclear = fuse_criterion(TOURNIQUET, _lab(seen={TOURNIQUET.key: "cannot_see"}))
    assert (unclear.outcome, unclear.done, unclear.explained) == (Outcome.NOT_PERFORMED, None, False)
    assert unclear.reason.startswith("Not explained, and the video did not show whether it was done.")

    explained_only = fuse_criterion(TOURNIQUET, _lab(seen={TOURNIQUET.key: "cannot_see"}, said={TOURNIQUET.key: [3]}))
    assert (explained_only.outcome, explained_only.uncertain, explained_only.done, explained_only.explained) == (Outcome.NOT_ASSESSABLE, True, None, True)
    assert "explained_not_seen" in explained_only.flags
    assert explained_only.reason.startswith("Explained, but the video did not show whether it was done.")


def test_consent_explained_and_agreed_is_sure_when_the_conversation_shows_who_spoke() -> None:
    finding = fuse_criterion(CONSENT, _lab(said={CONSENT.key: [0, 1]}))
    assert (finding.outcome, finding.uncertain, finding.flags) == (Outcome.PERFORMED, False, ())
    assert (finding.done, finding.explained) == (None, True)
    unknown = [Utterance(u.start_s, u.end_s, u.text, "unknown") for u in LAB_LINES]
    unsure = fuse_criterion(CONSENT, _lab(said={CONSENT.key: [0]}, utterances=unknown))
    assert (unsure.outcome, unsure.uncertain, unsure.flags) == (Outcome.PERFORMED, True, ("speaker_unattributed",))
    assert unsure.reason.endswith("It was not clear from the conversation whether the learner said it.")


def test_explanations_may_come_before_the_step_but_spoken_steps_keep_their_time() -> None:
    early = [Utterance(1.0, 3.0, "I would use numbing cream first.", "learner"), *LAB_LINES[1:]]
    cream = fuse_criterion(CREAM, _lab(said={CREAM.key: [0]}, utterances=early, steps={**_lab().steps, "preparation": StepFinding("preparation", "found", 30.0, 35.0)}))  # type: ignore[dict-item]
    assert (cream.outcome, cream.flags) == (Outcome.PERFORMED, ())
    consent = fuse_criterion(CONSENT, _lab(said={CONSENT.key: [0]}, steps={**_lab().steps, "preparation": StepFinding("preparation", "found", 30.0, 35.0)}))  # type: ignore[dict-item]
    assert "outside_step_window" in consent.flags


def test_a_skill_lab_finding_without_a_clip_is_not_credited_and_says_why() -> None:
    blink = [Utterance(8.0, 8.0, "Numbing cream first.", "learner")]
    finding = fuse_criterion(CREAM, _lab(said={CREAM.key: [0]}, utterances=blink))
    assert (finding.outcome, finding.uncertain, finding.explained) == (Outcome.NOT_ASSESSABLE, True, None)
    assert finding.reason.startswith("Not credited: no moment in the recording could be pointed at. Explained:")


def test_skill_lab_findings_report_how_the_item_is_shown() -> None:
    findings = fuse(_lab(seen={SHARPS.key: "not_performed"}, said={SHARPS.key: [4], CREAM.key: [2]}))
    payload = {f["criterionKey"]: f for f in (finding.to_dict() for finding in findings)}
    assert {key: (p["shownBy"], p["done"], p["explained"]) for key, p in payload.items()} == {
        CONSENT.key: ("saying", None, True),  # its example phrase is in the first line
        CREAM.key: ("explaining", None, True),
        TOURNIQUET.key: ("doing_and_explaining", None, False),
        SHARPS.key: ("doing", False, True),
    }
    assert "shownBy" not in fuse(_inputs())[0].to_dict()  # rubrics without it report as before
