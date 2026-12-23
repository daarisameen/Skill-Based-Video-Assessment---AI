"""Checking that a curriculum competency code describes the skill it is mapped to.

Curricula renumber their competencies between versions, so a code can name one task in the curriculum a batch was
admitted under and another task in a later one. When faculty map a certifiable skill to codes, the language model
reads the skill and each code's own text in the curriculum version that applies and says whether they describe the
same task. It never suggests or changes a code: faculty confirm every mapping, and without a model (or when the call
fails) a mapping is left unchecked rather than refused.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from loguru import logger
from pydantic import BaseModel, Field

from skillvideo_ai import prompts

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from skillvideo_ai.adapters import LanguageModel, UsageRecord

COMPETENCY_CHECK_STAGE = "competency_check"
COMPETENCY_CHECK_TIMEOUT_S = 60.0
MAX_ITEMS = 60
VERDICT_MATCHES = "matches"
VERDICT_DIFFERENT = "different"
VERDICT_UNSURE = "unsure"
VERDICT_UNCHECKED = "unchecked"
_NO_TEXT = "The curriculum has no text for this code, so it could not be compared with the skill."
_NOT_CHECKED = "The AI could not check this mapping just now."


@dataclass(frozen=True)
class CompetencyItem:
    """One mapping to check: the skill as faculty name it, and the code with its text in one curriculum version."""

    key: str
    skill: str
    code: str
    description: str
    curriculum: str = ""


@dataclass(frozen=True)
class CompetencyVerdict:
    key: str
    verdict: str
    reason: str


class _Verdict(BaseModel):
    key: str
    verdict: Literal["matches", "different", "unsure"]
    reason: str = Field(default="", description="One short sentence saying why")


class CompetencyAnswer(BaseModel):
    results: list[_Verdict]


async def check_competencies(
    language: LanguageModel | None,
    items: Sequence[CompetencyItem],
    report: Callable[[UsageRecord], Awaitable[None]],
) -> tuple[list[CompetencyVerdict], str | None]:
    """A verdict for every item, in order, and the model that gave them (None when none did)."""
    asked = [item for item in items if item.description.strip()]
    verdicts: dict[str, CompetencyVerdict] = {item.key: CompetencyVerdict(item.key, VERDICT_UNSURE, _NO_TEXT) for item in items if not item.description.strip()}
    model_name: str | None = None
    if asked and language is not None:
        try:
            answer, usage = await asyncio.wait_for(
                language.complete_json(COMPETENCY_CHECK_STAGE, prompts.COMPETENCY_CHECK_SYSTEM, prompts.competency_check_prompt(asked), CompetencyAnswer),
                timeout=COMPETENCY_CHECK_TIMEOUT_S,
            )
        except Exception as error:  # an unchecked mapping is shown as such; the request itself must not fail
            logger.warning(f"[clinical-skills] Competency mappings were not checked: {type(error).__name__}: {error}")
        else:
            await report(usage)
            model_name = language.name
            wanted = {item.key for item in asked}
            for result in answer.results:
                if result.key in wanted and result.key not in verdicts:
                    verdicts[result.key] = CompetencyVerdict(result.key, result.verdict, " ".join(result.reason.split())[:300])
    return [verdicts.get(item.key) or CompetencyVerdict(item.key, VERDICT_UNCHECKED, _NOT_CHECKED) for item in items], model_name
