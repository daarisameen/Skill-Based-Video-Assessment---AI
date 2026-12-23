"""The ``skillvideo`` command: templates, and check without a model and with a fake pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from skillvideo_ai import app_api, cli, workspace
from skillvideo_ai.settings import get_settings
from skillvideo_ai.workspace import Workspace

if TYPE_CHECKING:
    from pathlib import Path

MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + bytes(1024)
TEMPLATE = "hand-hygiene-who.v1"


def test_templates_lists_the_bundled_rubrics(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["templates"]) == 0
    out = capsys.readouterr().out
    assert TEMPLATE in out
    assert "bls-adult-mannequin.v1" in out
    assert cli.main(["templates", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {t["name"] for t in listed} == {TEMPLATE, "bls-adult-mannequin.v1"}
    assert set(listed[0]) == {"name", "skillKey", "title", "version"}


def test_the_module_runs_as_the_command() -> None:
    done = subprocess.run([sys.executable, "-m", "skillvideo_ai", "templates"], capture_output=True, text=True, check=False)
    assert done.returncode == 0
    assert TEMPLATE in done.stdout


def _video(tmp_path: Path) -> Path:
    video = tmp_path / "attempt.mp4"
    video.write_bytes(MP4)
    return video


def test_check_without_a_model_fails_fast_with_the_health_reason(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_api, "media_tools_available", lambda: True)
    code = cli.main(["check", "--template", TEMPLATE, "--video", str(_video(tmp_path))])
    assert code == 1
    err = capsys.readouterr().err
    assert "AI is not ready" in err
    assert "GOOGLE_API_KEY" in err
    assert Workspace.from_settings(get_settings()).list_runs() == []


def test_check_refuses_missing_files_and_wrong_combinations(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["check", "--template", TEMPLATE, "--video", str(tmp_path / "missing.mp4")]) == 2
    assert "does not exist" in capsys.readouterr().err
    assert cli.main(["check", "--template", TEMPLATE, "--choose", "2", "--video", str(_video(tmp_path))]) == 2
    assert "--checklist" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["check", "--video", str(_video(tmp_path))])  # neither --checklist nor --template


def test_check_runs_the_pipeline_saves_the_run_and_writes_the_report(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_run_attempt(request: Any, deps: Any, progress: Any) -> dict[str, Any]:
        await progress("Checking recording quality")
        await progress("Scoring the criteria")
        prefix = request.storage.output_prefix
        keys = [criterion.key for criterion in request.rubric.criteria]
        result = {
            "outcome": "analysed",
            "timings": {"totalMs": 72000},
            "quality": {"passed": True, "message": None, "checks": []},
            "models": {"vision": "google:fake", "visionUnavailable": None, "speech": None, "speechUnavailable": "The recording has no sound."},
            "warnings": ["The recording has no sound."],
            "findings": [
                {
                    "criterionKey": key,
                    "outcome": "performed",
                    "uncertain": False,
                    "flags": [],
                    "evidence": [{"startS": 3.0, "endS": 9.0, "modality": "vision", "note": ""}],
                    "runs": [],
                    "reason": "Seen.",
                }
                for key in keys
            ],
        }
        await deps.store.upload_json(request.storage.container, f"{prefix}result.json", result)
        return {"attempt_id": request.attempt_id, "outcome": "analysed", "result_path": f"{prefix}result.json", "recording_path": None}

    monkeypatch.setattr(app_api, "ai_readiness", lambda _config: {"vision": "google:fake", "speech": "none", "ready": True, "reason": None})
    monkeypatch.setattr(workspace, "run_attempt", fake_run_attempt)
    out = tmp_path / "out"

    code = cli.main(["check", "--template", TEMPLATE, "--video", str(_video(tmp_path)), "--out", str(out)])

    printed = capsys.readouterr().out
    assert code == 0
    assert "Scoring the criteria" in printed
    assert "Result: Completed in 1 min 12 s" in printed
    assert "0:03-0:09" in printed
    [run] = Workspace.from_settings(get_settings()).list_runs()
    assert (run.status, run.skill_key) == ("completed", "hand-hygiene-who")
    assert run.id in printed
    assert json.loads((out / "result.json").read_text())["outcome"] == "analysed"
    report = (out / "report.md").read_text()
    assert report.startswith(f"# {run.skill_title}: video check")
    assert "| 1 |" in report
    assert "The recording has no sound." in report
