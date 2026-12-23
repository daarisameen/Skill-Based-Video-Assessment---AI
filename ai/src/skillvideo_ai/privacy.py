"""Whose recording a job is about, and where a model processes data.

Any configured model may process any recording. Faces are not blurred: recordings are kept and analysed as they
were filmed. Each model adapter states its ``Placement``: which provider receives the data, where, and whether it
runs on your own hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Subject(str, Enum):
    """Whose recording this is."""

    REAL_STUDENT = "real_student"
    STAGED = "staged"
    PUBLIC_DATASET = "public_dataset"


@dataclass(frozen=True)
class Placement:
    """Where a model provider processes data."""

    provider: str
    location: str | None
    self_hosted: bool
