"""Ground truth from the PSKUS hospital hand-washing dataset (Zenodo 4537209, CC BY-SA 4.0).

The dataset has videos ``DataSetN/<folder>/<name>.mp4`` and, per annotator,
``DataSetN/Annotations/Annotator<k>/<name>.json`` with one label per frame:
``is_washing`` and a WHO movement ``code`` (1-6, 7 for turning the tap off, 0
for anything else). Labels are merged as the dataset's authors did: videos
with fewer than two annotators are skipped, a frame's code needs a strict
majority, and frames within the annotators' reaction time of a change are left
out of the comparison.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

DATASET_FPS = 30.0
REACTION_FRAMES = 15
MIN_SEGMENT_S = 1.0
TAP_CODE = 7
UNKNOWN = -1
CODE_TO_STEP = {1: "palm_to_palm", 2: "palm_over_dorsum", 3: "fingers_interlaced", 4: "backs_of_fingers", 5: "thumbs", 6: "fingertips"}
_MIN_ANNOTATORS = 2


@dataclass(frozen=True)
class GroundTruthStep:
    """Whether a WHO step happens in a video, and its first occurrence."""

    step_key: str
    present: bool
    start_s: float | None
    end_s: float | None


@dataclass(frozen=True)
class LabelledVideo:
    """One video with its merged labels: ``codes`` per frame (reaction frames masked) and step times."""

    name: str
    video: Path
    annotators: int
    codes: tuple[int, ...]
    steps: dict[str, GroundTruthStep]


def merge_codes(per_annotator: list[list[int]]) -> list[int]:
    """Strict-majority code per frame (tap-off folded into 'other'); UNKNOWN where annotators disagree."""
    frames = min(len(codes) for codes in per_annotator)
    needed = (len(per_annotator) + 2) // 2
    merged: list[int] = []
    for index in range(frames):
        votes = Counter(0 if codes[index] == TAP_CODE else codes[index] for codes in per_annotator)
        code, count = votes.most_common(1)[0]
        merged.append(code if count >= needed else UNKNOWN)
    return merged


def mask_reactions(codes: list[int], frames: int = REACTION_FRAMES) -> list[int]:
    """Set frames within ``frames`` of a code change to UNKNOWN (annotator reaction time)."""
    masked = list(codes)
    for index in range(1, len(codes)):
        if codes[index] != codes[index - 1]:
            for near in range(max(0, index - frames), min(len(codes), index + frames)):
                masked[near] = UNKNOWN
    return masked


def ground_truth_steps(codes: list[int], fps: float = DATASET_FPS) -> dict[str, GroundTruthStep]:
    """For each WHO step: present if any run of its code lasts ``MIN_SEGMENT_S``; times of the first such run."""
    result: dict[str, GroundTruthStep] = {}
    for code, step_key in CODE_TO_STEP.items():
        first: tuple[float, float] | None = None
        start: int | None = None
        for index, value in enumerate([*codes, None]):
            if value == code and start is None:
                start = index
            elif value != code and start is not None:
                if (index - start) / fps >= MIN_SEGMENT_S:
                    first = (start / fps, index / fps)
                    break
                start = None
        result[step_key] = GroundTruthStep(step_key, first is not None, first[0] if first else None, first[1] if first else None)
    return result


def _codes(path: Path) -> list[int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [int(label.get("code", 0)) if label.get("is_washing", True) else 0 for label in data.get("labels", [])]


def load_dataset(root: Path, *, limit: int | None = None) -> list[LabelledVideo]:
    """Videos with at least two annotators, with merged per-frame codes and ground-truth steps."""
    groups: dict[tuple[Path, str], list[Path]] = {}
    for annotation in sorted(root.glob("DataSet*/Annotations/Annotator*/*.json")):
        dataset_dir = annotation.parents[2]
        groups.setdefault((dataset_dir, annotation.stem), []).append(annotation)
    videos: list[LabelledVideo] = []
    for (dataset_dir, name), files in sorted(groups.items()):
        if len(files) < _MIN_ANNOTATORS:
            continue
        candidates = [p for p in dataset_dir.rglob(f"{name}.mp4") if "Annotations" not in p.parts]
        if not candidates:
            continue
        merged = merge_codes([_codes(path) for path in files])
        videos.append(
            LabelledVideo(
                name=name,
                video=candidates[0],
                annotators=len(files),
                codes=tuple(mask_reactions(merged)),
                steps=ground_truth_steps(merged),
            )
        )
        if limit is not None and len(videos) >= limit:
            break
    return videos
