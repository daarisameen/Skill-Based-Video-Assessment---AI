"""A run's result as text: the command line's per-item summary and a short Markdown report.

Both read the stored run: its rubric (item titles, critical flags) and the pipeline's ``result.json`` (findings with
outcomes, evidence times and reasons; quality checks; warnings; the models used).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from skillvideo_ai.workspace import Run

OUTCOME_LABELS = {"performed": "Performed", "not_performed": "Not performed", "not_assessable": "Not assessable"}
MARKS = {"performed": "✓", "not_performed": "✗", "not_assessable": "?"}
STATUS_LABELS = {
    "completed": "Completed",
    "quality_failed": "The recording did not pass the quality check",
    "failed": "Failed",
    "cancelled": "Cancelled",
    "queued": "Queued",
    "processing": "Processing",
}
_TITLE_WIDTH = 58
_REASON_WIDTH = 160
_MAX_SPANS = 3


@dataclass(frozen=True)
class Item:
    """One checklist item and what the AI found for it."""

    number: int
    key: str
    title: str
    critical: bool
    outcome: str | None  # None: the result has no finding for it
    uncertain: bool
    reason: str
    spans: tuple[tuple[float, float], ...]


def clock(seconds: float) -> str:
    """``m:ss``, or ``h:mm:ss`` from an hour."""
    total = max(0, round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def duration(seconds: float) -> str:
    """``3 min 12 s`` or ``42 s``."""
    total = max(0, round(seconds))
    minutes, secs = divmod(total, 60)
    return f"{minutes} min {secs} s" if minutes else f"{secs} s"


def items(run: Run) -> list[Item]:
    """The rubric's items in order, each with its finding."""
    findings = {str(f.get("criterionKey")): f for f in (run.result or {}).get("findings") or [] if isinstance(f, dict)}
    rows = []
    for number, criterion in enumerate(run.rubric.get("criteria") or [], start=1):
        key = str(criterion.get("key"))
        finding = findings.get(key) or {}
        spans = []
        for evidence in finding.get("evidence") or []:
            start, end = evidence.get("startS"), evidence.get("endS")
            if isinstance(start, (int, float)):
                span = (float(start), float(end) if isinstance(end, (int, float)) else float(start))
                if span not in spans:
                    spans.append(span)
        rows.append(
            Item(
                number=number,
                key=key,
                title=str(criterion.get("title") or key),
                critical=bool(criterion.get("critical")),
                outcome=finding.get("outcome"),
                uncertain=bool(finding.get("uncertain")),
                reason=str(finding.get("reason") or ""),
                spans=tuple(sorted(spans)),
            )
        )
    return rows


def span_text(spans: tuple[tuple[float, float], ...]) -> str:
    """Evidence times, such as ``0:12-0:18, 1:05``."""
    shown = [clock(start) if end - start < 1 else f"{clock(start)}-{clock(end)}" for start, end in spans[:_MAX_SPANS]]
    more = len(spans) - _MAX_SPANS
    return ", ".join(shown) + (f" (+{more} more)" if more > 0 else "")


def counts(rows: list[Item]) -> str:
    """``17 items: 11 performed, 4 not performed, 2 not assessable; 5 unsure``."""
    tally = {outcome: sum(1 for row in rows if row.outcome == outcome) for outcome in OUTCOME_LABELS}
    parts = [f"{tally[outcome]} {label.lower()}" for outcome, label in OUTCOME_LABELS.items()]
    missing = sum(1 for row in rows if row.outcome is None)
    if missing:
        parts.append(f"{missing} without a result")
    unsure = sum(1 for row in rows if row.uncertain)
    return f"{len(rows)} items: " + ", ".join(parts) + (f"; {unsure} unsure" if unsure else "")


def _shorten(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1].rstrip() + "…"


def _models(result: dict[str, Any]) -> list[str]:
    models = result.get("models") or {}
    lines = []
    for name, label in (("vision", "Vision"), ("speech", "Speech")):
        if models.get(name):
            lines.append(f"{label}: {models[name]}")
        elif models.get(f"{name}Unavailable"):
            lines.append(f"{label}: not used ({models[f'{name}Unavailable']})")
    return lines


def failed_checks(result: dict[str, Any] | None) -> list[str]:
    """Messages of the quality checks the recording failed."""
    checks = ((result or {}).get("quality") or {}).get("checks") or []
    return [str(check.get("message") or check.get("key")) for check in checks if isinstance(check, dict) and check.get("passed") is False]


def summary_lines(run: Run) -> list[str]:
    """The per-item summary the command line prints."""
    result = run.result or {}
    lines = [f"Result: {STATUS_LABELS.get(run.status, run.status)}"]
    total_ms = (result.get("timings") or {}).get("totalMs")
    if isinstance(total_ms, (int, float)):
        lines[0] += f" in {duration(total_ms / 1000)}"
    if run.error and run.status != "quality_failed":
        lines.append(f"  {run.error.message}")
    lines.extend(f"  ✗ {message}" for message in failed_checks(result))
    rows = items(run) if result.get("findings") is not None else []
    if rows:
        lines.append(f"Skill: {run.skill_title} ({counts(rows)})")
        lines.append("")
        for row in rows:
            label = OUTCOME_LABELS.get(row.outcome or "", "No result")
            tags = [label] + (["unsure"] if row.uncertain else []) + (["critical"] if row.critical else [])
            title = _shorten(row.title, _TITLE_WIDTH)
            lines.append(f" {MARKS.get(row.outcome or '', '·')} {row.number:>2}. {title:<{_TITLE_WIDTH}}  {', '.join(tags):<32} {span_text(row.spans)}".rstrip())
            if row.reason:
                lines.append(f"       {_shorten(row.reason, _REASON_WIDTH)}")
        missed = [row for row in rows if row.critical and row.outcome == "not_performed"]
        if missed:
            lines.append("")
            lines.append("Critical items not performed: " + "; ".join(f"{row.number}. {row.title}" for row in missed))
    models = _models(result)
    if models:
        lines.append("")
        lines.append("Models: " + "; ".join(models))
    warnings = [str(w) for w in result.get("warnings") or []]
    if warnings:
        lines.append("Notes:")
        lines.extend(f"  - {_shorten(w, _REASON_WIDTH)}" for w in warnings)
    return lines


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _when(value: str | None) -> str:
    if not value:
        return ""
    try:
        return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return value


def markdown_report(run: Run) -> str:
    """A short Markdown report of a run: what was checked, the result per item, quality and notes."""
    result = run.result or {}
    rows = items(run) if result.get("findings") is not None else []
    out = [f"# {_cell(run.skill_title)}: video check", ""]
    out += ["| | |", "| --- | --- |"]
    out.append(f"| Video | {_cell(run.video_file_name)} |")
    out.append(f"| Checked | {_when(run.finished_at or run.updated_at)} |")
    out.append(f"| Result | {_cell(STATUS_LABELS.get(run.status, run.status))} |")
    if rows:
        out.append(f"| Items | {counts(rows)} |")
    for line in _models(result):
        name, _, value = line.partition(": ")
        out.append(f"| {name} | {_cell(value)} |")
    out.append(f"| Run | {run.id} |")
    out.append("")
    if run.error and run.status != "quality_failed":
        out += [f"**{_cell(run.error.message)}**", ""]
    if rows:
        out += ["## Items", "", "| # | Item | Result | Evidence | Why |", "| ---: | --- | --- | --- | --- |"]
        for row in rows:
            title = _cell(row.title) + (" **(critical)**" if row.critical else "")
            label = OUTCOME_LABELS.get(row.outcome or "", "No result") + (" (unsure)" if row.uncertain else "")
            out.append(f"| {row.number} | {title} | {label} | {span_text(row.spans)} | {_cell(row.reason)} |")
        out.append("")
    checks = (result.get("quality") or {}).get("checks") or []
    if checks:
        out += ["## Recording quality", ""]
        for check in checks:
            passed = check.get("passed")
            mark = "Passed" if passed else ("Failed" if passed is False else "Not checked")
            out.append(f"- {mark}: {_cell(check.get('message') or check.get('key'))}")
        out.append("")
    warnings = result.get("warnings") or []
    if warnings:
        out += ["## Notes", ""] + [f"- {_cell(w)}" for w in warnings] + [""]
    out.append("_Checked by AI. Watch the cited moments in the video before relying on a result._")
    return "\n".join(out) + "\n"
