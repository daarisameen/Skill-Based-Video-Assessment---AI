"""Run vision pass A over a labelled dataset and report agreement with the labels.

This is the discovery-phase smoke test: does the configured model find the WHO
hand-washing steps in public videos, and when? It never touches student data.

    python -m skillvideo_ai.evaluation.harness --data /path/to/PSKUS --limit 20 --out report.json
    python -m skillvideo_ai.evaluation.harness --data /path/to/PSKUS --vision google:gemini-3.5-flash

Needs ffmpeg and the service settings (for the model credentials).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from skillvideo_ai.evaluation.metrics import cohens_kappa, gwet_ac1, observed_agreement, share_within
from skillvideo_ai.evaluation.pskus import load_dataset
from skillvideo_ai.fusion import STEP_FOUND
from skillvideo_ai.media import make_silent_proxy, probe
from skillvideo_ai.rubric import load_bundled_rubric

if TYPE_CHECKING:
    from skillvideo_ai.adapters import VisionModel
    from skillvideo_ai.evaluation.pskus import LabelledVideo
    from skillvideo_ai.rubric import Rubric

LOCALISATION_TOLERANCE_S = 2.0


def score_video(video: LabelledVideo, found: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-step comparison of the model's findings with the labels."""
    rows = []
    for step_key, truth in video.steps.items():
        finding = found.get(step_key)
        predicted = bool(finding) and finding.status == STEP_FOUND
        error = None
        if predicted and truth.present and finding.start_s is not None and finding.end_s is not None:
            error = max(abs(finding.start_s - (truth.start_s or 0.0)), abs(finding.end_s - (truth.end_s or 0.0)))
        rows.append(
            {
                "video": video.name,
                "stepKey": step_key,
                "labelPresent": truth.present,
                "modelFound": predicted,
                "labelStartS": truth.start_s,
                "labelEndS": truth.end_s,
                "modelStartS": finding.start_s if finding else None,
                "modelEndS": finding.end_s if finding else None,
                "localisationErrorS": error,
            }
        )
    return rows


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Presence agreement (with chance-corrected scores) and localisation within the step-time tolerance."""
    labels = [row["labelPresent"] for row in rows]
    model = [row["modelFound"] for row in rows]
    errors = [row["localisationErrorS"] for row in rows if row["localisationErrorS"] is not None]
    per_step: dict[str, Any] = {}
    for step_key in sorted({row["stepKey"] for row in rows}):
        subset = [row for row in rows if row["stepKey"] == step_key]
        per_step[step_key] = {
            "agreement": observed_agreement([r["labelPresent"] for r in subset], [r["modelFound"] for r in subset]),
            "withinTolerance": share_within([r["localisationErrorS"] for r in subset if r["localisationErrorS"] is not None], LOCALISATION_TOLERANCE_S).to_dict(),
        }
    return {
        "steps": len(rows),
        "presenceAgreement": observed_agreement(labels, model),
        "presenceKappa": cohens_kappa(labels, model),
        "presenceAc1": gwet_ac1(labels, model, categories=[True, False]),
        "localisedWithin2s": share_within(errors, LOCALISATION_TOLERANCE_S).to_dict(),
        "perStep": per_step,
    }


async def evaluate(videos: list[LabelledVideo], vision: VisionModel, rubric: Rubric, fps: float) -> dict[str, Any]:
    """Run pass A on each video's silent proxy and compare with the labels."""
    rows: list[dict[str, Any]] = []
    usage: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="clinical-skills-eval-") as tmp:
        for index, video in enumerate(videos, start=1):
            proxy = Path(tmp) / f"{index}.mp4"
            try:
                info = await asyncio.to_thread(probe, video.video)
                await asyncio.to_thread(make_silent_proxy, video.video, proxy, duration_s=info.duration_s)
                found, record = await vision.find_steps(proxy, info.duration_s, rubric, fps)
            except Exception as error:
                logger.warning(f"[clinical-skills-eval] {video.name}: {error}")
                failures.append({"video": video.name, "error": str(error)})
                continue
            usage.append(record.to_dict())
            rows.extend(score_video(video, {finding.step_key: finding for finding in found}))
            logger.info(f"[clinical-skills-eval] {index}/{len(videos)} {video.name}")
    return {"model": vision.name, "rubric": rubric.reference, "videos": len(videos), "failures": failures, "summary": summarise(rows), "rows": rows, "usage": usage}


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="PSKUS dataset root (contains DataSet1, DataSet2, ...)")
    parser.add_argument("--rubric", default="hand-hygiene-who.v1")
    parser.add_argument("--vision", default=None, help="provider:model, overriding FEATURE_MODELS")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("clinical-skills-eval.json"))
    args = parser.parse_args()

    from skillvideo_ai.adapters import build_vision
    from skillvideo_ai.config import ModelChoice, load_config

    config = load_config()
    if args.vision:
        config = replace(config, vision=ModelChoice.parse(args.vision))
    vision, reason = build_vision(config)
    if vision is None:
        parser.error(reason or "No vision model is configured.")
    videos = load_dataset(args.data, limit=args.limit)
    if not videos:
        parser.error(f"No videos with two or more annotators under {args.data}.")
    report = asyncio.run(evaluate(videos, vision, load_bundled_rubric(args.rubric), args.fps))
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"[clinical-skills-eval] Report written to {args.out}: {json.dumps(report['summary'], default=str)[:400]}")


if __name__ == "__main__":
    main()
