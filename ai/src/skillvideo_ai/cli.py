"""The ``skillvideo`` command (also ``python -m skillvideo_ai``).

- ``skillvideo serve [--host 127.0.0.1] [--port 8180] [--reload]``   the service: API, media and the built web app
- ``skillvideo templates``                                         the bundled rubrics
- ``skillvideo check (--checklist FILE [--context FILE ...] [--choose N] | --template NAME) --video FILE [--out DIR]``
  checks one video without the service, saving the skill and the run in the data folder like the API does

Exit codes of ``check``: 0 completed, 1 failed (or not set up), 2 a choice is needed or the arguments are wrong,
3 the recording did not pass the quality check.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from skillvideo_ai.config import ClinicalSkillsConfig
    from skillvideo_ai.workspace import Run, Skill, Workspace

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_QUALITY = 3
EXIT_INTERRUPTED = 130
PACKAGE_DIR = Path(__file__).resolve().parent


class CheckError(Exception):
    """Stops ``check`` with a message and an exit code."""

    def __init__(self, message: str, code: int = EXIT_FAILED) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skillvideo", description="Check a video of a clinical skill against its checklist with AI.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="{serve,templates,check}")

    serve = commands.add_parser("serve", help="start the service (API, media and the built web app)", description="Start the service. There is no login: keep it on 127.0.0.1.")
    serve.add_argument("--host", help="address to listen on (default: HOST, 127.0.0.1)")
    serve.add_argument("--port", type=int, help="port (default: PORT, 8180)")
    serve.add_argument("--reload", action="store_true", help="restart when the code changes (development)")

    templates = commands.add_parser("templates", help="list the bundled rubrics", description="List the bundled rubrics (use one with check --template NAME).")
    templates.add_argument("--json", action="store_true", help="print JSON")

    check = commands.add_parser(
        "check",
        help="check one video without the service",
        description="Check one video against a checklist file or a bundled rubric, in this process. The skill and the run are saved in the data folder, so they show in the web app.",
        epilog="Exit codes: 0 completed, 1 failed, 2 a choice is needed, 3 the recording did not pass the quality check.",
    )
    source = check.add_mutually_exclusive_group(required=True)
    source.add_argument("--checklist", type=Path, metavar="FILE", help="checklist file: PDF, Word (.docx), Excel (.xlsx), text, CSV or a photo")
    source.add_argument("--template", metavar="NAME", help="a bundled rubric (see: skillvideo templates)")
    check.add_argument("--context", type=Path, nargs="+", action="extend", default=[], metavar="FILE", help="up to 5 files that help read the checklist (session plan, notes)")
    check.add_argument("--choose", type=int, metavar="N", help="which checklist to use when the file holds several (1, 2, ...)")
    check.add_argument("--video", type=Path, required=True, metavar="FILE", help="the video: MP4, MOV or WebM, at most 380 MB")
    check.add_argument("--out", type=Path, metavar="DIR", help="also write result.json and report.md here")
    check.add_argument("-v", "--verbose", action="store_true", help="show the pipeline's log")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; returns the exit code."""
    args = _parser().parse_args(argv)
    if args.command == "serve":
        return serve(args.host, args.port, reload=args.reload)
    if args.command == "templates":
        return templates(as_json=args.json)
    return check(args)


# --- serve -----------------------------------------------------------------------------------------------------


def serve(host: str | None, port: int | None, *, reload: bool) -> int:
    """Start uvicorn with the app."""
    import uvicorn

    from skillvideo_ai.settings import get_settings

    settings = get_settings()
    host = host or settings.HOST
    if host not in {"127.0.0.1", "localhost", "::1"}:
        logger.warning(f"Listening on {host}: there is no login, so anyone who can reach this address can use the service and its videos.")
    uvicorn.run("skillvideo_ai.main:app", host=host, port=port or settings.PORT, reload=reload, reload_dirs=[str(PACKAGE_DIR)] if reload else None)
    return EXIT_OK


# --- templates -------------------------------------------------------------------------------------------------


def templates(*, as_json: bool = False) -> int:
    """Print the bundled rubrics."""
    from skillvideo_ai.rubric import load_bundled_rubric
    from skillvideo_ai.workspace import bundled_templates

    found = bundled_templates()
    if as_json:
        print(json.dumps(found, indent=2))
        return EXIT_OK
    width = max((len(t["name"]) for t in found), default=4)
    print(f"{'NAME':<{width}}  {'VERSION':>7}  {'ITEMS':>5}  TITLE")
    for template in found:
        item_count = len(load_bundled_rubric(template["name"]).criteria)
        print(f"{template['name']:<{width}}  {template['version']:>7}  {item_count:>5}  {template['title']}")
    print("\nUse one with: skillvideo check --template NAME --video FILE")
    return EXIT_OK


# --- check -----------------------------------------------------------------------------------------------------


def _say(text: str = "") -> None:
    print(text, flush=True)


def _log_to_stderr(*, verbose: bool) -> None:
    """Warnings only (no tracebacks: a failed run's reason is printed with the result) unless --verbose."""
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO" if verbose else "WARNING",
        format="<dim>{time:HH:mm:ss}</dim> <level>{level: <7}</level> {message}",
        filter=(lambda _record: True) if verbose else (lambda record: record["exception"] is None),
    )


def _file(path: Path, what: str) -> Path:
    path = path.expanduser()
    if not path.is_file():
        msg = f"The {what} {path} does not exist."
        raise CheckError(msg, EXIT_USAGE)
    return path


def check(args: argparse.Namespace) -> int:
    """Check one video; prints the summary and returns the exit code."""
    _log_to_stderr(verbose=args.verbose)
    from skillvideo_ai.app_api import ai_readiness
    from skillvideo_ai.config import load_config
    from skillvideo_ai.settings import get_settings
    from skillvideo_ai.workspace import Workspace

    config = load_config()
    workspace = Workspace.from_settings(get_settings())
    run_ids: list[str] = []
    try:
        if args.template and (args.context or args.choose is not None):
            msg = "--context and --choose go with --checklist, not --template."
            raise CheckError(msg, EXIT_USAGE)
        video = _file(args.video, "video")
        files = [_file(args.checklist, "checklist"), *(_file(path, "context file") for path in args.context)] if args.checklist else []
        readiness = ai_readiness(config)
        if not readiness["ready"]:
            msg = f"AI is not ready: {readiness['reason']}"
            raise CheckError(msg)
        run = asyncio.run(_check(args, workspace, config, video, files, run_ids))
    except CheckError as error:
        print(error.message, file=sys.stderr)
        return error.code
    except KeyboardInterrupt:
        if run_ids:
            asyncio.run(workspace.cancel(run_ids[0]))
            print(f"\nStopped. Run {run_ids[0]} is marked cancelled; retry it from the web app.", file=sys.stderr)
        else:
            print("\nStopped.", file=sys.stderr)
        return EXIT_INTERRUPTED
    return _report(run, args.out)


async def _check(args: argparse.Namespace, workspace: Workspace, config: ClinicalSkillsConfig, video: Path, files: list[Path], run_ids: list[str]) -> Run:
    """Everything that calls a model, in one event loop: read the skill, store the video, process the run."""
    from skillvideo_ai.pipeline import build_deps
    from skillvideo_ai.workspace import WorkspaceError

    try:
        skill = await _skill(args, workspace, config, files)
        with video.open("rb") as handle:
            run = await asyncio.to_thread(workspace.create_run, skill, video.name, handle)
    except WorkspaceError as error:
        raise CheckError(error.message) from error
    run_ids.append(run.id)
    size_mb = video.stat().st_size / (1024 * 1024)
    _say(f"Checking {video.name} ({size_mb:.1f} MB) against '{skill.title}' as run {run.id}")
    started = time.monotonic()
    last: list[str] = []

    def on_stage(stage: str) -> None:
        if not last or last[-1] != stage:
            last.append(stage)
            _say(f"  [{_elapsed(time.monotonic() - started)}] {stage}")

    final = await workspace.process(run.id, build_deps(config, workspace.store), on_stage=on_stage)
    if final is None:
        msg = "The run was deleted while it was being processed."
        raise CheckError(msg)
    return final


def _elapsed(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}:{secs:02d}"


async def _skill(args: argparse.Namespace, workspace: Workspace, config: ClinicalSkillsConfig, files: list[Path]) -> Skill:
    """The skill to check against: a bundled rubric, or the chosen checklist of a file (read once, then reused)."""
    from skillvideo_ai.adapters import build_checklist_language
    from skillvideo_ai.workspace import NotFoundError, bundled_templates

    if args.template:
        try:
            skill = workspace.skill_from_template(args.template)
        except NotFoundError as error:
            names = ", ".join(t["name"] for t in bundled_templates())
            msg = f"There is no template '{args.template}'. Templates: {names}"
            raise CheckError(msg, EXIT_USAGE) from error
        _say(f"Skill: {skill.title} ({skill.item_count} items, template {args.template})")
        return skill

    checklist, *context = files
    language, reason = build_checklist_language(config)
    _say(f"Reading the checklist {checklist.name}" + (f" with {len(context)} context file(s)" if context else ""))
    read = await workspace.skills_from_checklist(checklist.name, checklist.read_bytes(), [(path.name, path.read_bytes()) for path in context], language, reason)
    for warning in read.warnings:
        _say(f"  Note: {warning}")
    skills = read.skills
    if len(skills) > 1 and args.choose is None:
        listing = "\n".join(f"  {number}. {skill.title} ({skill.item_count} items)" for number, skill in enumerate(skills, start=1))
        msg = f"{checklist.name} holds {len(skills)} checklists:\n{listing}\nRun again with --choose N to pick the one the video shows (the file is not read again)."
        raise CheckError(msg, EXIT_USAGE)
    number = args.choose or 1
    if not 1 <= number <= len(skills):
        msg = f"--choose {number}: {checklist.name} holds {len(skills)} checklist(s)."
        raise CheckError(msg, EXIT_USAGE)
    skill = skills[number - 1]
    _say(f"Skill: {skill.title} ({skill.item_count} items{', read before' if read.reused else ''}; key {skill.key})")
    for warning in skill.warnings:
        _say(f"  Note: {warning}")
    return skill


def _report(run: Run, out: Path | None) -> int:
    from skillvideo_ai.report import markdown_report, summary_lines

    _say()
    for line in summary_lines(run):
        _say(line)
    if out is not None:
        out = out.expanduser()
        out.mkdir(parents=True, exist_ok=True)
        if run.result is not None:
            (out / "result.json").write_text(json.dumps(run.result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out / "report.md").write_text(markdown_report(run), encoding="utf-8")
        _say(f"\nWrote {'result.json and ' if run.result is not None else ''}report.md to {out}")
    _say(f"Saved as run {run.id}: open /runs/{run.id} in the web app.")
    if run.status == "completed":
        return EXIT_OK
    return EXIT_QUALITY if run.status == "quality_failed" else EXIT_FAILED


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
