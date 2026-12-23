"""Learner feedback assembled from faculty-written lines.

Every line a learner reads was written by faculty in the rubric; nothing is
generated. The design allowed a language model to pick and order the lines,
but ordering is a fixed rule here so the same findings always give the same
feedback: critical criteria not performed first, then other criteria not
performed, then those the AI could not assess, then those performed. Each
line carries the time of its first evidence so the learner can jump to it.

The lines are stored in ``result.json`` with the findings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from skillvideo_ai.fusion import ORDER_OUT_OF_ORDER
from skillvideo_ai.rubric import Outcome

if TYPE_CHECKING:
    from skillvideo_ai.fusion import CriterionFinding
    from skillvideo_ai.rubric import Rubric

_ORDER = {Outcome.NOT_PERFORMED: 1, Outcome.NOT_ASSESSABLE: 2, Outcome.PERFORMED: 3}


@dataclass(frozen=True)
class FeedbackItem:
    """One faculty-written line chosen for a criterion's outcome."""

    criterion_key: str
    title: str
    outcome: Outcome
    critical: bool
    uncertain: bool
    line: str
    at_s: float | None
    order: str | None = None  # when the item was done out of order: what came first that should not have

    def to_dict(self) -> dict[str, object]:
        """Serialise for the job result."""
        data: dict[str, object] = {
            "criterionKey": self.criterion_key,
            "title": self.title,
            "outcome": self.outcome.value,
            "critical": self.critical,
            "uncertain": self.uncertain,
            "line": self.line,
            "atS": None if self.at_s is None else round(self.at_s, 2),
        }
        if self.order:
            data["order"] = self.order
        return data


def _rank(item: FeedbackItem) -> int:
    if item.outcome is Outcome.NOT_PERFORMED and item.critical:
        return 0
    return _ORDER[item.outcome]


def build_feedback(rubric: Rubric, findings: list[CriterionFinding]) -> list[FeedbackItem]:
    """Feedback items in a fixed order; ties keep rubric order."""
    by_key = {finding.criterion_key: finding for finding in findings}
    items: list[FeedbackItem] = []
    for criterion in rubric.criteria:
        finding = by_key.get(criterion.key)
        if finding is None:
            continue
        items.append(
            FeedbackItem(
                criterion_key=criterion.key,
                title=criterion.title,
                outcome=finding.outcome,
                critical=criterion.critical,
                uncertain=finding.uncertain,
                line=criterion.feedback.for_outcome(finding.outcome),
                at_s=min((evidence.start_s for evidence in finding.evidence), default=None),
                order=finding.order.note if finding.order is not None and finding.order.status == ORDER_OUT_OF_ORDER else None,
            )
        )
    return sorted(items, key=_rank)
