"""Agreement and error metrics for comparing the AI with human raters.

All functions are pure and work on plain lists, so the evaluation harness,
the tests and any notebook compute the numbers the same way.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Proportion:
    """A proportion with its Wilson 95% confidence interval."""

    successes: int
    total: int
    low: float
    high: float

    @property
    def value(self) -> float | None:
        """The observed proportion, or None for an empty sample."""
        return None if self.total == 0 else self.successes / self.total

    def to_dict(self) -> dict[str, object]:
        """Serialise for reports."""
        value = self.value
        return {
            "successes": self.successes,
            "total": self.total,
            "value": None if value is None else round(value, 4),
            "ci95": [round(self.low, 4), round(self.high, 4)],
        }


def wilson(successes: int, total: int, z: float = Z_95) -> Proportion:
    """Wilson score interval; with 9 of 10 it is about 0.60-0.98."""
    if total <= 0:
        return Proportion(successes=0, total=0, low=0.0, high=1.0)
    if not 0 <= successes <= total:
        msg = "successes must be between 0 and total."
        raise ValueError(msg)
    phat = successes / total
    denominator = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denominator
    return Proportion(successes=successes, total=total, low=max(0.0, centre - margin), high=min(1.0, centre + margin))


def _paired(first: Sequence[Hashable], second: Sequence[Hashable]) -> list[tuple[Hashable, Hashable]]:
    if len(first) != len(second):
        msg = "Both raters must rate the same items."
        raise ValueError(msg)
    return list(zip(first, second))


def observed_agreement(first: Sequence[Hashable], second: Sequence[Hashable]) -> float | None:
    """Share of items both raters labelled the same."""
    pairs = _paired(first, second)
    if not pairs:
        return None
    return sum(1 for a, b in pairs if a == b) / len(pairs)


def cohens_kappa(first: Sequence[Hashable], second: Sequence[Hashable]) -> float | None:
    """Cohen's kappa for two raters and nominal categories.

    Returns None for an empty sample and 1.0 when both raters used a single,
    identical category throughout (agreement is perfect but kappa is undefined).
    """
    pairs = _paired(first, second)
    if not pairs:
        return None
    total = len(pairs)
    agreement = sum(1 for a, b in pairs if a == b) / total
    first_counts = Counter(a for a, _ in pairs)
    second_counts = Counter(b for _, b in pairs)
    expected = sum(first_counts[c] * second_counts[c] for c in first_counts) / (total * total)
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(agreement, 1.0) else 0.0
    return (agreement - expected) / (1 - expected)


def gwet_ac1(first: Sequence[Hashable], second: Sequence[Hashable], categories: Sequence[Hashable] | None = None) -> float | None:
    """Gwet's AC1 for two raters and nominal categories.

    AC1 stays stable when one outcome dominates (most criteria "performed"),
    where kappa collapses. ``categories`` should list every possible outcome
    so that unused categories still count.
    """
    pairs = _paired(first, second)
    if not pairs:
        return None
    labels = list(categories) if categories else sorted({label for pair in pairs for label in pair}, key=str)
    if len(labels) < 2:  # noqa: PLR2004
        return 1.0
    total = len(pairs)
    agreement = sum(1 for a, b in pairs if a == b) / total
    counts = Counter(label for pair in pairs for label in pair)
    chance = sum((counts[label] / (2 * total)) * (1 - counts[label] / (2 * total)) for label in labels) / (len(labels) - 1)
    if math.isclose(chance, 1.0):
        return 1.0
    return (agreement - chance) / (1 - chance)


def share_within(errors: Sequence[float], tolerance: float) -> Proportion:
    """Share of absolute errors no larger than ``tolerance``."""
    within = sum(1 for error in errors if abs(error) <= tolerance)
    return wilson(within, len(errors))


def word_error_rate(reference: str, hypothesis: str) -> float | None:
    """Word error rate: word-level edit distance over reference length."""
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()
    if not ref_words:
        return None if not hyp_words else 1.0
    previous = list(range(len(hyp_words) + 1))
    for i, ref_word in enumerate(ref_words, start=1):
        current = [i] + [0] * len(hyp_words)
        for j, hyp_word in enumerate(hyp_words, start=1):
            substitution = previous[j - 1] + (ref_word != hyp_word)
            current[j] = min(previous[j] + 1, current[j - 1] + 1, substitution)
        previous = current
    return previous[-1] / len(ref_words)


def run_consistency(runs: Sequence[Sequence[Hashable]]) -> Proportion:
    """Share of items whose outcome was identical in every run.

    ``runs`` holds one sequence per item, each with that item's outcome per run.
    """
    identical = sum(1 for outcomes in runs if outcomes and len(set(outcomes)) == 1)
    return wilson(identical, len(runs))
