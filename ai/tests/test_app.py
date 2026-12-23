"""The app layer: skills from checklists and templates, runs through the job machinery, media, health and the web app.

No network and no keys: the language model is a fake, and the pipeline is replaced by a fake attempt runner that
writes a result the way the real one does.
"""

# ruff: noqa: ARG001, ARG002 - fakes keep the signatures of the interfaces they replace

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from skillvideo_ai import api, app_api
from skillvideo_ai.adapters import ModelCallError, UsageRecord
from skillvideo_ai.config import ClinicalSkillsConfig
from skillvideo_ai.main import create_app
from skillvideo_ai.models import AttemptJobRequest
from skillvideo_ai.pipeline import WAITING_FOR_WORKER, ModelUnavailableError, PipelineDeps
from skillvideo_ai.privacy import Placement
from skillvideo_ai.storage import LocalFolderStore, UnsafePathError
from skillvideo_ai.workspace import RUN_ID, Run, TooLargeError, Workspace, checklist_key, now_iso

if TYPE_CHECKING:
    from pathlib import Path

CONTAINER = "clinical-skills"
MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + bytes(range(256)) * 8
CHECKLIST = b"IV cannulation\n1. Performs hand hygiene\n2. Introduces self and confirms the patient's identity\n"
TEMPLATE = "hand-hygiene-who.v1"

DRAFT: dict[str, Any] = {
    "title": "IV cannulation",
    "view": "other",
    "steps": [
        {
            "title": "Preparation",
            "onCamera": "The learner cleans their hands and greets the patient.",
            "items": [
                {
                    "text": "Performs hand hygiene",
                    "shownBy": "doing",
                    "critical": True,
                    "question": "Does the learner rub their hands with sanitiser?",
                    "performedWhen": "Both hands are rubbed together with sanitiser before touching the patient.",
                },
                {
                    "text": "Introduces self and confirms the patient's identity",
                    "shownBy": "saying",
                    "say": "The learner says their name and asks the patient's name.",
                    "phrases": ["my name is", "what is your name"],
                },
            ],
        },
    ],
}


class FakeLanguage:
    """Reads every checklist as ``DRAFT`` (titled from the outline); counts its calls."""

    name = "google:fake-language"
    placement = Placement("google", None, self_hosted=False)

    def __init__(self, outline: list[str] | None = None, *, fail: bool = False) -> None:
        self.outline = outline or ["IV cannulation"]
        self.fail = fail
        self.calls: list[str] = []

    async def complete_json(self, stage: str, system: str, prompt: str, schema: type[BaseModel], attachment: Any = None) -> tuple[Any, UsageRecord]:
        self.calls.append(stage)
        if self.fail:
            msg = "quota exhausted"
            raise ModelCallError(msg)
        usage = UsageRecord(stage, "google", "fake", 10, 5, 1.0)
        if stage == "checklist_outline":
            return schema.model_validate({"checklists": [{"title": title, "firstItem": "Performs hand hygiene", "itemCount": 2} for title in self.outline]}), usage
        found = re.search(r"Read only checklist (\d+) of \d+", prompt)
        draft = copy.deepcopy(DRAFT)
        draft["title"] = self.outline[int(found.group(1)) - 1] if found else self.outline[0]
        return schema.model_validate(draft), usage


class FakePipeline:
    """Stands in for ``run_attempt``: reports stages, writes the processed recording and result.json like the pipeline."""

    def __init__(self) -> None:
        self.requests: list[AttemptJobRequest] = []
        self.failures: list[BaseException] = []  # raised by the next calls, in order
        self.quality_failed = False

    async def __call__(self, request: AttemptJobRequest, deps: PipelineDeps, progress: Any) -> dict[str, Any]:
        self.requests.append(request)
        await progress(WAITING_FOR_WORKER)
        await progress("Checking recording quality")
        if self.failures:
            raise self.failures.pop(0)
        prefix = request.storage.output_prefix
        recording = f"{prefix}recording.mp4"
        source = deps.store.resolve(request.storage.container, request.storage.recording_path)  # type: ignore[attr-defined]
        await deps.store.upload_file(request.storage.container, recording, source, "video/mp4")
        keys = [criterion.key for criterion in request.rubric.criteria]
        result: dict[str, Any] = {"attemptId": request.attempt_id, "timings": {"totalMs": 1500}, "warnings": []}
        if self.quality_failed:
            result |= {
                "outcome": "quality_failed",
                "quality": {
                    "passed": False,
                    "message": "Please record this attempt again. The video is too dark.",
                    "checks": [{"key": "brightness", "passed": False, "value": 10, "threshold": ">= 40", "message": "The video is too dark."}],
                },
            }
        else:
            result |= {
                "outcome": "analysed",
                "quality": {"passed": True, "message": None, "checks": [{"key": "brightness", "passed": True, "value": 120, "threshold": ">= 40", "message": None}]},
                "models": {"vision": "google:fake", "visionUnavailable": None, "speech": None, "speechUnavailable": "Transcription is switched off."},
                "findings": [
                    {
                        "criterionKey": key,
                        "outcome": "performed" if index == 0 else "not_performed",
                        "uncertain": index == 1,
                        "flags": [],
                        "evidence": [{"startS": 12.0, "endS": 18.5, "modality": "vision", "note": "hands rubbed"}] if index == 0 else [],
                        "runs": [],
                        "reason": "Seen clearly." if index == 0 else "Not seen.",
                    }
                    for index, key in enumerate(keys)
                ],
            }
        await deps.store.upload_json(request.storage.container, f"{prefix}result.json", result)
        return {"attempt_id": request.attempt_id, "outcome": result["outcome"], "result_path": f"{prefix}result.json", "recording_path": recording}


@pytest.fixture
def pipeline() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def workspace(isolated_settings: Path, pipeline: FakePipeline) -> Workspace:
    return Workspace(isolated_settings, isolated_settings / "media", CONTAINER, attempt_runner=pipeline)


@pytest.fixture
def language() -> FakeLanguage:
    return FakeLanguage()


@pytest.fixture
def client(workspace: Workspace, language: FakeLanguage) -> TestClient:
    app = create_app()
    deps = PipelineDeps(config=ClinicalSkillsConfig(), store=workspace.store, vision=None, vision_unavailable="off", speech=None, speech_unavailable="off")
    app.dependency_overrides[app_api.get_workspace] = lambda: workspace
    app.dependency_overrides[app_api.get_run_deps] = lambda: deps
    app.dependency_overrides[app_api.get_checklist_language] = lambda: (language, None)
    app.dependency_overrides[api.get_feedback_language_model] = lambda: None
    app.dependency_overrides[api.get_clinical_skills_config] = _no_key_config
    app.dependency_overrides[app_api.require_ai_ready] = lambda: None
    return TestClient(app)


def _no_key_config() -> ClinicalSkillsConfig:
    return ClinicalSkillsConfig()


def _upload_checklist(client: TestClient, content: bytes = CHECKLIST, name: str = "iv.md", context: list[tuple[str, bytes]] | None = None) -> Any:
    files = [("file", (name, content, "text/markdown"))] + [("context", (file, data, "text/plain")) for file, data in context or []]
    return client.post("/api/skills/from-checklist", files=files)


def _start_run(client: TestClient, skill_key: str, video: bytes = MP4, name: str = "attempt.mp4") -> Any:
    return client.post("/api/runs", data={"skillKey": skill_key}, files={"video": (name, video, "video/mp4")})


def _template_skill(client: TestClient) -> dict[str, Any]:
    response = client.post("/api/skills/from-template", json={"name": TEMPLATE})
    assert response.status_code == 200
    return response.json()


# --- Skills ----------------------------------------------------------------------------------------------------


def test_checklist_key_is_the_original_systems_key() -> None:
    content, context = b"checklist", [b"plan", b"notes"]
    parts = ["reader-4", hashlib.sha256(content).hexdigest().upper(), *sorted(hashlib.sha256(c).hexdigest().upper() for c in context)]
    expected = "checklist-" + hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
    assert checklist_key(content, context) == expected
    assert checklist_key(content, reversed(context)) == expected  # context order does not matter
    assert checklist_key(content) != expected
    assert re.fullmatch(r"checklist-[0-9a-f]{16}", checklist_key(content))


def test_a_checklist_file_becomes_a_saved_skill(client: TestClient, language: FakeLanguage, isolated_settings: Path) -> None:
    response = _upload_checklist(client, context=[("plan.txt", b"Session plan: IV cannulation on an arm trainer.")])
    assert response.status_code == 200
    body = response.json()
    assert body["reused"] is False
    [skill] = body["skills"]
    assert skill["key"] == checklist_key(CHECKLIST, [b"Session plan: IV cannulation on an arm trainer."])
    assert (skill["title"], skill["source"], skill["sourceFileName"], skill["itemCount"]) == ("IV cannulation", "checklist", "iv.md", 2)
    assert skill["contextFileNames"] == ["plan.txt"]
    assert [c["title"] for c in skill["rubric"]["criteria"]] == ["Performs hand hygiene", "Introduces self and confirms the patient's identity"]
    assert (isolated_settings / "skills" / f"{skill['key']}.json").is_file()
    assert language.calls  # the model read it

    listed = client.get("/api/skills").json()
    assert [s["key"] for s in listed] == [skill["key"]]
    assert "rubric" not in listed[0]
    assert client.get(f"/api/skills/{skill['key']}").json()["rubric"]["skillKey"] == skill["key"]


def test_the_same_checklist_again_reuses_its_skills_without_a_model_call(client: TestClient, language: FakeLanguage) -> None:
    first = _upload_checklist(client).json()
    calls = len(language.calls)
    client.app.dependency_overrides[app_api.get_checklist_language] = lambda: (None, "GOOGLE_API_KEY is not set.")  # type: ignore[attr-defined]
    again = _upload_checklist(client, name="renamed.md")
    assert again.status_code == 200
    assert again.json()["reused"] is True
    assert [s["key"] for s in again.json()["skills"]] == [s["key"] for s in first["skills"]]
    assert len(language.calls) == calls


def test_a_file_with_several_checklists_gives_one_skill_each_in_order(client: TestClient) -> None:
    client.app.dependency_overrides[app_api.get_checklist_language] = lambda: (FakeLanguage(["IV cannulation", "Wound dressing"]), None)  # type: ignore[attr-defined]
    skills = _upload_checklist(client).json()["skills"]
    key = checklist_key(CHECKLIST)
    assert [(s["key"], s["title"]) for s in skills] == [(f"{key}-1", "IV cannulation"), (f"{key}-2", "Wound dressing")]
    again = _upload_checklist(client).json()
    assert again["reused"] is True
    assert [s["key"] for s in again["skills"]] == [f"{key}-1", f"{key}-2"]


def test_a_new_checklist_without_a_language_model_is_refused_with_the_reason(client: TestClient) -> None:
    client.app.dependency_overrides[app_api.get_checklist_language] = lambda: (None, "GOOGLE_API_KEY is not set.")  # type: ignore[attr-defined]
    response = _upload_checklist(client)
    assert response.status_code == 503
    assert "GOOGLE_API_KEY" in response.json()["detail"]


def test_files_that_cannot_be_read_get_a_readable_reason(client: TestClient) -> None:
    empty = _upload_checklist(client, content=b"")
    assert empty.status_code == 422
    assert "empty" in empty.json()["detail"]
    old_word = _upload_checklist(client, content=b"\xd0\xcf\x11\xe0 old word file", name="checklist.doc")
    assert old_word.status_code == 422
    assert old_word.json()["detail"]
    client.app.dependency_overrides[app_api.get_checklist_language] = lambda: (FakeLanguage(fail=True), None)  # type: ignore[attr-defined]
    failing = _upload_checklist(client)
    assert failing.status_code == 502
    assert "Try again" in failing.json()["detail"]


def test_a_template_skill_is_made_once(client: TestClient) -> None:
    first = _template_skill(client)
    assert (first["source"], first["sourceFileName"]) == ("template", TEMPLATE)
    assert first["itemCount"] == len(first["rubric"]["criteria"])
    assert _template_skill(client)["createdAt"] == first["createdAt"]
    assert client.post("/api/skills/from-template", json={"name": "no-such-template"}).status_code == 404
    names = [t["name"] for t in client.get("/api/templates").json()]
    assert TEMPLATE in names
    assert set(client.get("/api/templates").json()[0]) == {"name", "skillKey", "title", "version"}


def test_deleting_a_skill_keeps_its_runs(client: TestClient) -> None:
    skill = _template_skill(client)
    run = _start_run(client, skill["key"]).json()
    assert client.delete(f"/api/skills/{skill['key']}").status_code == 204
    assert client.get(f"/api/skills/{skill['key']}").status_code == 404
    kept = client.get(f"/api/runs/{run['id']}").json()
    assert kept["rubric"]["skillKey"] == skill["key"]
    assert client.delete(f"/api/skills/{skill['key']}").status_code == 404


# --- Runs ------------------------------------------------------------------------------------------------------


def test_a_run_goes_through_the_job_and_shows_its_result(client: TestClient, pipeline: FakePipeline, workspace: Workspace) -> None:
    skill = _template_skill(client)
    accepted = _start_run(client, skill["key"])
    assert accepted.status_code == 202
    queued = accepted.json()
    assert RUN_ID.match(queued["id"])
    assert (queued["status"], queued["skillKey"], queued["skillTitle"], queued["videoFileName"]) == ("queued", skill["key"], skill["title"], "attempt.mp4")
    assert queued["videoUrl"] == f"/media/{CONTAINER}/runs/{queued['id']}/upload/original.mp4"
    assert queued["result"] is None
    assert queued["error"] is None

    run = client.get(f"/api/runs/{queued['id']}").json()
    assert (run["status"], run["stage"], run["error"]) == ("completed", "Completed", None)
    assert run["videoUrl"] == f"/media/{CONTAINER}/runs/{run['id']}/processed/recording.mp4"
    assert run["result"]["outcome"] == "analysed"
    assert len(run["result"]["findings"]) == len(run["rubric"]["criteria"])
    assert client.get(run["videoUrl"]).content == MP4
    assert workspace.store.resolve(CONTAINER, f"runs/{run['id']}/upload/original.mp4").is_file()  # the original is kept

    [request] = pipeline.requests
    assert (request.lane.value, request.subject.value, request.analysis.value) == ("practice", "real_student", "full")
    assert (request.fail_on_model_outage, request.delete_original, request.attempt_code, request.learner_audio_channel, request.qcpr_path) == (True, False, None, None, None)
    assert (request.storage.container, request.storage.recording_path, request.storage.output_prefix) == (CONTAINER, f"runs/{run['id']}/upload/original.mp4", f"runs/{run['id']}/processed/")

    [listed] = client.get("/api/runs").json()
    assert listed["id"] == run["id"]
    assert "result" not in listed
    assert "rubric" not in listed

    draft = client.post(f"/api/runs/{run['id']}/feedback-draft")
    assert draft.status_code == 200
    assert draft.json()["generatedBy"] == "rules"
    assert {item["criterionKey"] for item in draft.json()["items"]} <= {c["key"] for c in run["rubric"]["criteria"]}


def test_without_the_ai_set_up_a_video_is_refused_with_the_health_reason(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    skill = _template_skill(client)
    monkeypatch.setattr(app_api, "media_tools_available", lambda: True)
    del client.app.dependency_overrides[app_api.require_ai_ready]  # type: ignore[attr-defined]
    refused = _start_run(client, skill["key"])
    assert refused.status_code == 503
    assert refused.json()["detail"] == client.get("/health").json()["ai"]["reason"]
    assert client.get("/api/runs").json() == []


def test_runs_are_listed_newest_first(client: TestClient) -> None:
    skill = _template_skill(client)
    first = _start_run(client, skill["key"]).json()["id"]
    second = _start_run(client, skill["key"]).json()["id"]
    assert [run["id"] for run in client.get("/api/runs").json()] == [second, first]


def test_videos_that_are_not_videos_are_refused(client: TestClient, isolated_settings: Path) -> None:
    skill = _template_skill(client)
    wrong_type = _start_run(client, skill["key"], name="notes.txt")
    assert wrong_type.status_code == 415
    disguised = _start_run(client, skill["key"], video=b"just some text, not a video at all")
    assert disguised.status_code == 415
    assert "does not look like" in disguised.json()["detail"]
    assert _start_run(client, "checklist-0000000000000000").status_code == 404
    assert client.get("/api/runs").json() == []
    assert not any((isolated_settings / "media" / CONTAINER / "runs").glob("*/upload/*"))


def test_a_too_large_video_is_refused_and_nothing_is_kept(workspace: Workspace) -> None:
    skill = workspace.skill_from_template(TEMPLATE)
    with pytest.raises(TooLargeError, match="larger than"):
        workspace.create_run(skill, "big.mp4", _Stream(MP4 * 10), max_bytes=len(MP4) * 2)
    assert TooLargeError.status == 413
    assert workspace.list_runs() == []
    assert not list((workspace.store.root / CONTAINER).glob("runs/*"))


class _Stream:
    def __init__(self, data: bytes) -> None:
        self.data, self.at = data, 0

    def read(self, size: int = -1) -> bytes:
        chunk = self.data[self.at : self.at + size] if size >= 0 else self.data[self.at :]
        self.at += len(chunk)
        return chunk


def test_a_model_outage_fails_the_run_and_a_retry_processes_it_again(client: TestClient, pipeline: FakePipeline) -> None:
    pipeline.failures.append(ModelUnavailableError("The AI model could not be reached (step finding); the job can be run again later."))
    skill = _template_skill(client)
    run_id = _start_run(client, skill["key"]).json()["id"]
    failed = client.get(f"/api/runs/{run_id}").json()
    assert (failed["status"], failed["error"]["code"]) == ("failed", "model_unavailable")
    assert "could not be reached" in failed["error"]["message"]
    assert failed["result"] is None

    retried = client.post(f"/api/runs/{run_id}/retry")
    assert retried.status_code == 202
    assert retried.json()["status"] == "queued"
    done = client.get(f"/api/runs/{run_id}").json()
    assert (done["status"], done["tries"], done["error"]) == ("completed", 2, None)
    assert client.post(f"/api/runs/{run_id}/retry").status_code == 409  # a completed run is not retried


def test_any_other_failure_is_failed_with_its_reason(client: TestClient, pipeline: FakePipeline) -> None:
    pipeline.failures.append(RuntimeError("the codec is not supported"))
    run_id = _start_run(client, _template_skill(client)["key"]).json()["id"]
    run = client.get(f"/api/runs/{run_id}").json()
    assert (run["status"], run["error"]["code"]) == ("failed", "failed")
    assert "the codec is not supported" in run["error"]["message"]


def test_a_recording_that_fails_the_quality_check_says_why(client: TestClient, pipeline: FakePipeline) -> None:
    pipeline.quality_failed = True
    run_id = _start_run(client, _template_skill(client)["key"]).json()["id"]
    run = client.get(f"/api/runs/{run_id}").json()
    assert (run["status"], run["error"]["code"]) == ("quality_failed", "quality_failed")
    assert "too dark" in run["error"]["message"]
    assert run["result"]["outcome"] == "quality_failed"
    assert client.post(f"/api/runs/{run_id}/feedback-draft").status_code == 409
    pipeline.quality_failed = False
    assert client.post(f"/api/runs/{run_id}/retry").status_code == 202
    assert client.get(f"/api/runs/{run_id}").json()["status"] == "completed"


def test_deleting_a_run_removes_its_files(client: TestClient, workspace: Workspace) -> None:
    run_id = _start_run(client, _template_skill(client)["key"]).json()["id"]
    folder = workspace.store.root / CONTAINER / "runs" / run_id
    assert (folder / "processed" / "result.json").is_file()
    assert client.delete(f"/api/runs/{run_id}").status_code == 204
    assert not folder.exists()
    assert client.get(f"/api/runs/{run_id}").status_code == 404
    assert client.delete(f"/api/runs/{run_id}").status_code == 404
    assert client.get("/api/runs/not-a-run-id").status_code == 404


def test_cancelling_stops_a_queued_run_and_leaves_a_finished_one(workspace: Workspace) -> None:
    skill = workspace.skill_from_template(TEMPLATE)
    queued = workspace.create_run(skill, "a.mp4", _Stream(MP4))
    cancelled = asyncio.run(workspace.cancel(queued.id))
    assert cancelled.status == "cancelled"
    assert asyncio.run(workspace.process(queued.id, _deps(workspace))).status == "cancelled"  # nothing to process
    assert workspace.prepare_retry(queued.id).status == "queued"
    done = asyncio.run(workspace.process(queued.id, _deps(workspace)))
    assert done is not None
    assert done.status == "completed"
    assert asyncio.run(workspace.cancel(queued.id)).status == "completed"


def test_a_run_cancelled_by_another_process_stops_at_its_next_stage(workspace: Workspace, pipeline: FakePipeline) -> None:
    skill = workspace.skill_from_template(TEMPLATE)
    run = workspace.create_run(skill, "a.mp4", _Stream(MP4))
    stages: list[str] = []

    def cancel_from_elsewhere(stage: str) -> None:
        stages.append(stage)
        stored = workspace.get_run(run.id)
        assert stored is not None
        workspace.save_run(stored.model_copy(update={"status": "cancelled"}))

    final = asyncio.run(workspace.process(run.id, _deps(workspace), on_stage=cancel_from_elsewhere))
    assert final is not None
    assert final.status == "cancelled"
    assert stages == [WAITING_FOR_WORKER]
    assert final.result is None


def _deps(workspace: Workspace) -> PipelineDeps:
    return PipelineDeps(config=ClinicalSkillsConfig(), store=workspace.store, vision=None, vision_unavailable="off", speech=None, speech_unavailable="off")


def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def _stored_run(workspace: Workspace, status: str, worker_pid: int | None) -> Run:
    skill = workspace.skill_from_template(TEMPLATE)
    run = workspace.create_run(skill, "a.mp4", _Stream(MP4))
    return workspace.save_run(run.model_copy(update={"status": status, "stage": "Inspecting each step", "worker_pid": worker_pid}))


def test_runs_left_unfinished_are_interrupted_at_startup_and_can_be_retried(workspace: Workspace) -> None:
    processing = _stored_run(workspace, "processing", _dead_pid())
    queued = _stored_run(workspace, "queued", None)
    elsewhere = _stored_run(workspace, "processing", os.getppid())  # a live process, such as the command line
    with TestClient(create_app()) as client:  # the app's startup reads the same data folder
        for run_id in (processing.id, queued.id):
            run = client.get(f"/api/runs/{run_id}").json()
            assert (run["status"], run["error"]["code"]) == ("failed", "interrupted")
            assert "Retry" in run["error"]["message"]
        assert client.get(f"/api/runs/{elsewhere.id}").json()["status"] == "processing"
    retried = workspace.prepare_retry(processing.id)
    assert (retried.status, retried.error) == ("queued", None)


def test_a_run_whose_process_exited_is_interrupted_when_read(workspace: Workspace) -> None:
    run = _stored_run(workspace, "processing", _dead_pid())
    stored = workspace.require_run(run.id)
    assert stored.status == "failed"
    assert stored.error is not None
    assert stored.error.code == "interrupted"
    assert [r.status for r in workspace.list_runs()] == ["failed"]


def test_stored_runs_keep_the_documented_shape(workspace: Workspace) -> None:
    run = _stored_run(workspace, "completed", None)
    data = json.loads((workspace.runs_dir / f"{run.id}.json").read_text())
    for field in ("id", "skillKey", "skillTitle", "status", "stage", "createdAt", "updatedAt", "videoFileName", "videoUrl", "error", "result", "rubric"):
        assert field in data
    assert data["createdAt"] <= now_iso()


# --- Media -----------------------------------------------------------------------------------------------------


def _media_file(workspace: Workspace, data: bytes = MP4) -> str:
    path = "runs/0123456789abcdef0123456789abcdef/upload/original.mp4"
    target = workspace.store.resolve(CONTAINER, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return f"/media/{CONTAINER}/{path}"


def test_media_supports_range_requests_for_seeking(client: TestClient, workspace: Workspace) -> None:
    url = _media_file(workspace)
    whole = client.get(url)
    assert whole.status_code == 200
    assert whole.headers["content-type"] == "video/mp4"
    assert whole.headers["accept-ranges"] == "bytes"
    part = client.get(url, headers={"Range": "bytes=10-19"})
    assert part.status_code == 206
    assert part.content == MP4[10:20]
    assert part.headers["content-range"] == f"bytes 10-19/{len(MP4)}"
    tail = client.get(url, headers={"Range": f"bytes={len(MP4) - 5}-"})
    assert tail.content == MP4[-5:]
    assert client.head(url).headers["content-length"] == str(len(MP4))


@pytest.mark.parametrize(
    "path",
    [
        "/media/clinical-skills/..%2F..%2Fsecret.txt",
        "/media/clinical-skills/runs/..%2F..%2F..%2Fsecret.txt",
        "/media/clinical-skills/%2Fetc%2Fpasswd",
        "/media/clinical-skills/runs%5C..%5C..%5Csecret.txt",
        "/media/other-container/secret.txt",
        "/media/clinical-skills",
        "/media/clinical-skills/",
        "/media/clinical-skills/runs/missing.mp4",
    ],
)
def test_media_never_serves_files_outside_its_folder(client: TestClient, workspace: Workspace, isolated_settings: Path, path: str) -> None:
    isolated_settings.mkdir(parents=True, exist_ok=True)
    (isolated_settings / "secret.txt").write_text("secret")
    (isolated_settings / "media" / "other-container").mkdir(parents=True, exist_ok=True)
    (isolated_settings / "media" / "other-container" / "secret.txt").write_text("secret")
    response = client.get(path)
    assert response.status_code == 404
    assert "secret" not in response.text


def test_media_refuses_a_link_that_leads_outside(client: TestClient, workspace: Workspace, isolated_settings: Path) -> None:
    isolated_settings.mkdir(parents=True, exist_ok=True)
    (isolated_settings / "secret.txt").write_text("secret")
    folder = workspace.store.root / CONTAINER / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "link.txt").symlink_to(isolated_settings / "secret.txt")
    assert client.get(f"/media/{CONTAINER}/runs/link.txt").status_code == 404


@pytest.mark.parametrize("path", ["../secret", "/etc/passwd", "runs/../../secret", "runs\\..\\secret", "", "runs/", "a//b", "a\x00b"])
def test_the_local_store_refuses_unsafe_paths(tmp_path: Path, path: str) -> None:
    with pytest.raises(UnsafePathError):
        LocalFolderStore(tmp_path).resolve(CONTAINER, path)
    with pytest.raises(UnsafePathError):
        LocalFolderStore(tmp_path).resolve("../media", "a.mp4")


# --- Health and the web app ------------------------------------------------------------------------------------


def test_health_says_what_to_set_when_ai_is_not_ready(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_api, "media_tools_available", lambda: True)
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["ai"]["vision"] == "google:gemini-3.5-flash"
    assert body["ai"]["ready"] is False
    assert "GOOGLE_API_KEY" in body["ai"]["reason"]
    assert ".env" in body["ai"]["reason"]

    client.app.dependency_overrides[api.get_clinical_skills_config] = lambda: ClinicalSkillsConfig(google_api_key="test-key")  # type: ignore[attr-defined]
    ready = client.get("/health").json()["ai"]
    assert (ready["ready"], ready["reason"]) == (True, None)
    monkeypatch.setattr(app_api, "media_tools_available", lambda: False)
    no_ffmpeg = client.get("/health").json()["ai"]
    assert no_ffmpeg["ready"] is False
    assert "ffmpeg" in no_ffmpeg["reason"]


def test_the_built_web_app_is_served_with_its_routes(isolated_settings: Path) -> None:
    client = TestClient(create_app())
    assert "npm run build" in client.get("/").json()["detail"]  # not built yet
    dist = isolated_settings.parent / "web-dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><div id=root></div>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    assert "id=root" in client.get("/").text
    assert "id=root" in client.get("/runs/0123").text  # the app's own route
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert client.get("/api/nothing-here").status_code == 404
    assert client.get("/media/nothing-here").status_code == 404
    (isolated_settings.parent / "secret.txt").write_text("secret")
    assert "secret" not in client.get("/..%2Fsecret.txt").text  # resolves outside dist: the app's page instead


def test_cors_allows_the_web_dev_server(client: TestClient) -> None:
    for origin in ("http://localhost:5180", "http://127.0.0.1:5180"):
        response = client.options("/api/skills", headers={"Origin": origin, "Access-Control-Request-Method": "GET"})
        assert response.headers["access-control-allow-origin"] == origin
    other = client.options("/api/skills", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in other.headers
