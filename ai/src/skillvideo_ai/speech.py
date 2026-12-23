"""Who said it, and what it meant.

Speaker attribution uses the clip-on microphone's channel; matching by
meaning asks the language model which transcript lines say what a spoken
check asks for, and, for a checklist item done with the hands, which lines
explain it (an explanation is reported, never credited as doing it).

The capture station records two channels: the learner's clip-on microphone
on one, the room on the other. For each utterance the channel levels are
compared; the learner's channel must be clearly louder for the utterance to
count as the learner's, and clearly quieter for it to belong to someone else.
Anything in between stays "unknown", which the fusion rules treat as
uncertain and send to faculty. With a mono recording, or no channel given,
the matching call also says who said each line from what is said: the
learner is the person doing the procedure; a patient, a parent, an actor or
an examiner is someone else. A line it cannot place stays "unknown".

Matching by meaning only points at transcript lines: the evidence quoted to
the student is always the transcribed words themselves, never the model's
paraphrase, and the speaker and timing rules in fusion still apply.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from skillvideo_ai import prompts
from skillvideo_ai.adapters import SpeechMatchResponse
from skillvideo_ai.fusion import SPEAKER_LEARNER, SPEAKER_OTHER, SPEAKER_UNKNOWN, Utterance
from skillvideo_ai.rubric import Criterion, Rubric, ShownBy, SpeechMatch

if TYPE_CHECKING:
    from skillvideo_ai.adapters import LanguageModel, UsageRecord
    from skillvideo_ai.media import MediaInfo

DEFAULT_MARGIN_DB = 3.0
ATTRIBUTION_CHANNEL = "channel"
ATTRIBUTION_CONTENT = "content"  # from what was said, by the language model (fusion.ATTRIBUTION_BY_CONTENT)
ATTRIBUTION_NONE = "none"
_SPEAKERS = {SPEAKER_LEARNER, SPEAKER_OTHER, SPEAKER_UNKNOWN}
_STEREO = 2
_EPSILON = 1e-10


def _level_db(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return 20.0 * float(np.log10(max(rms, _EPSILON)))


def attribution_mode(info: MediaInfo, learner_channel: int | None) -> str:
    """``channel`` when the recording can tell the learner apart, otherwise ``none``."""
    if learner_channel is None or info.audio_channels < _STEREO or learner_channel >= info.audio_channels:
        return ATTRIBUTION_NONE
    return ATTRIBUTION_CHANNEL


def attribute_speakers(
    utterances: list[Utterance],
    audio: np.ndarray,
    sample_rate: int,
    learner_channel: int,
    *,
    margin_db: float = DEFAULT_MARGIN_DB,
) -> list[Utterance]:
    """Label each utterance learner, other or unknown from the channel levels.

    Args:
        utterances: Timed utterances from transcription.
        audio: ``channels x samples`` floats, as :func:`media.read_wav` returns.
        sample_rate: Samples per second.
        learner_channel: Index of the clip-on microphone's channel.
        margin_db: How much louder (or quieter) the learner's channel must be.

    Returns:
        The utterances with ``speaker`` set.
    """
    if audio.ndim != _STEREO or audio.shape[0] < _STEREO or not 0 <= learner_channel < audio.shape[0]:
        return [replace(u, speaker=SPEAKER_UNKNOWN) for u in utterances]
    others = [index for index in range(audio.shape[0]) if index != learner_channel]
    labelled: list[Utterance] = []
    for utterance in utterances:
        start = max(0, int(utterance.start_s * sample_rate))
        end = min(audio.shape[1], max(start + 1, int(utterance.end_s * sample_rate)))
        learner_db = _level_db(audio[learner_channel, start:end])
        room_db = max(_level_db(audio[index, start:end]) for index in others)
        difference = learner_db - room_db
        if difference >= margin_db:
            speaker = SPEAKER_LEARNER
        elif difference <= -margin_db:
            speaker = SPEAKER_OTHER
        else:
            speaker = SPEAKER_UNKNOWN
        labelled.append(replace(utterance, speaker=speaker))
    return labelled


def meaning_criteria(rubric: Rubric) -> list[Criterion]:
    """Criteria whose spoken check is matched by meaning."""
    return [criterion for criterion in rubric.criteria if criterion.spoken is not None and criterion.spoken.match is SpeechMatch.MEANING]


def matched_criteria(rubric: Rubric) -> list[Criterion]:
    """Criteria the matching call looks for.

    Those are spoken checks matched by meaning, and items shown by doing (for whether they were explained).
    """
    meaning = {criterion.key for criterion in meaning_criteria(rubric)}
    return [criterion for criterion in rubric.criteria if criterion.key in meaning or criterion.shown_by is ShownBy.DOING]


@dataclass(frozen=True)
class MatchedSpeech:
    """What the matching call found."""

    matches: dict[str, list[int]]  # criterion -> indexes of the transcript lines that say it (possibly none)
    speakers: dict[int, str]  # transcript line -> learner, other or unknown, judged from what is said


async def match_by_meaning(language: LanguageModel, rubric: Rubric, utterances: list[Utterance]) -> tuple[MatchedSpeech, UsageRecord]:
    """For every criterion the call looks for, the transcript lines that say it, and who said each line."""
    criteria = matched_criteria(rubric)
    parsed, usage = await language.complete_json(
        "speech_matching",
        prompts.SPEECH_MATCHING_SYSTEM,
        prompts.speech_matching_prompt(rubric, criteria, utterances),
        SpeechMatchResponse,
    )
    matches: dict[str, set[int]] = {criterion.key: set() for criterion in criteria}
    for item in parsed.matches:
        if item.criterionKey in matches:
            matches[item.criterionKey].update(index for index in item.utteranceIndexes if 0 <= index < len(utterances))
    speakers = {line.index: line.speaker for line in parsed.speakers if 0 <= line.index < len(utterances) and line.speaker in _SPEAKERS}
    return MatchedSpeech({key: sorted(indexes) for key, indexes in matches.items()}, speakers), usage


def speakers_from_content(utterances: list[Utterance], speakers: dict[int, str]) -> list[Utterance]:
    """The utterances with the speakers the matching call judged from what was said; a line it left out stays unknown."""
    return [replace(u, speaker=speakers.get(index, SPEAKER_UNKNOWN)) for index, u in enumerate(utterances)]
