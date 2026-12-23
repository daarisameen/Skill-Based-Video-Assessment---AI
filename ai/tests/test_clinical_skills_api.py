"""The raw pipeline API (no login): job lifecycle and rubric endpoints."""

# ruff: noqa: ARG001 - fakes keep the signatures of the interfaces they replace

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from skillvideo_ai import api
from skillvideo_ai.config import ClinicalSkillsConfig
from skillvideo_ai.models import ATTEMPT_JOB_TASK_TYPE
from skillvideo_ai.pipeline import ModelUnavailableError, PipelineDeps
from skillvideo_ai.rubric import load_bundled_rubric
from skillvideo_ai.status import status_update

BLS = load_bundled_rubric("bls-adult-mannequin.v1").model_dump(mode="json", by_alias=True)
PREFIX = "org-1/attempts/a-1/"


class MemoryStatusStore:
    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}

    async def set_async(self, job_id: str, status: dict[str, Any]) -> None:
        self.jobs[job_id] = {**self.jobs.get(job_id, {}), **status}

    async def get_async(self, job_id: str) -> dict[str, Any] | None:
        return self.jobs.get(job_id)


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    store = MemoryStatusStore()
    calls: list[Any] = []

    async def fake_run_attempt(request: Any, deps: Any, progress: Any) -> dict[str, Any]:
        await progress("Scoring the criteria")
        calls.append(request)
        return {"attempt_id": request.attempt_id, "outcome": "analysed", "result_path": f"{PREFIX}result.json", "recording_path": f"{PREFIX}recording.mp4"}

    monkeypatch.setattr(api, "run_attempt", fake_run_attempt)
    deps = PipelineDeps(
        config=ClinicalSkillsConfig(),
        store=None,
        vision=None,
        vision_unavailable="off",
        speech=None,
        speech_unavailable="off",  # type: ignore[arg-type]
    )
    app.dependency_overrides[status_update] = lambda: store
    app.dependency_overrides[api.get_pipeline_deps] = lambda: deps
    return {"app": app, "client": TestClient(app), "store": store, "calls": calls}


def _job(container: str = "clinical-skills") -> dict[str, Any]:
    return {
        "attemptId": "a-1",
        "organizationId": "org-1",
        "lane": "practice",
        "subject": "real_student",
        "storage": {"container": container, "recordingPath": f"{PREFIX}upload/original.webm", "outputPrefix": PREFIX},
        "rubric": BLS,
        "attemptCode": "CS-A-1",
        "learnerAudioChannel": 0,
    }


def test_job_runs_and_reports_its_result(harness: dict[str, Any]) -> None:
    client = harness["client"]
    accepted = client.post("/api/v1/clinical-skills/jobs", json=_job())
    assert accepted.status_code == 202
    job_id = accepted.json()["jobId"]
    assert job_id.startswith("job_csk_")

    status = client.get(f"/api/v1/clinical-skills/jobs/{job_id}").json()
    assert status["status"] == "completed"
    assert status["attemptId"] == "a-1"
    assert status["resultPath"] == f"{PREFIX}result.json"
    assert status["recordingPath"] == f"{PREFIX}recording.mp4"
    assert status["outcome"] == "analysed"
    assert harness["calls"][0].lane.value == "practice"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ModelUnavailableError("The AI model could not be reached (step finding); the job can be run again later."), "model_unavailable"),
        (RuntimeError("boom"), None),
    ],
)
def test_a_failed_job_says_whether_running_it_again_may_work(harness: dict[str, Any], monkeypatch: pytest.MonkeyPatch, error: Exception, code: str | None) -> None:
    async def failing_run_attempt(request: Any, deps: Any, progress: Any) -> dict[str, Any]:
        harness["calls"].append(request)
        raise error

    monkeypatch.setattr(api, "run_attempt", failing_run_attempt)
    job_id = harness["client"].post("/api/v1/clinical-skills/jobs", json={**_job(), "failOnModelOutage": True}).json()["jobId"]

    status = harness["client"].get(f"/api/v1/clinical-skills/jobs/{job_id}").json()
    assert status["status"] == "failed"
    assert status["errorCode"] == code
    assert status["resultPath"] is None
    assert harness["calls"][0].fail_on_model_outage is True


def test_a_job_that_stopped_making_progress_is_reported_as_interrupted(harness: dict[str, Any]) -> None:
    harness["store"].jobs["job_csk_stale"] = {
        "task_type": ATTEMPT_JOB_TASK_TYPE,
        "attempt_id": "a-1",
        "status": "in_progress",
        "updated_at": (datetime.now(UTC) - timedelta(hours=1)).isoformat(),
    }
    status = harness["client"].get("/api/v1/clinical-skills/jobs/job_csk_stale").json()
    assert (status["status"], status["errorCode"]) == ("failed", "interrupted")


def test_a_running_or_finished_job_has_no_error_code(harness: dict[str, Any]) -> None:
    job_id = harness["client"].post("/api/v1/clinical-skills/jobs", json=_job()).json()["jobId"]
    assert harness["client"].get(f"/api/v1/clinical-skills/jobs/{job_id}").json()["errorCode"] is None
    harness["store"].jobs["job_csk_running"] = {"task_type": ATTEMPT_JOB_TASK_TYPE, "status": "in_progress", "updated_at": datetime.now(UTC).isoformat()}
    running = harness["client"].get("/api/v1/clinical-skills/jobs/job_csk_running").json()
    assert (running["status"], running["errorCode"]) == ("in_progress", None)


def test_other_containers_are_refused(harness: dict[str, Any]) -> None:
    response = harness["client"].post("/api/v1/clinical-skills/jobs", json=_job(container="course-files"))
    assert response.status_code == 400
    assert harness["calls"] == []


def test_invalid_rubric_is_rejected_before_queueing(harness: dict[str, Any]) -> None:
    body = _job()
    body["rubric"] = {**BLS, "criteria": []}
    assert harness["client"].post("/api/v1/clinical-skills/jobs", json=body).status_code == 422


def test_an_unknown_job_is_not_found(harness: dict[str, Any]) -> None:
    assert harness["client"].get("/api/v1/clinical-skills/jobs/job_csk_missing").status_code == 404
    assert harness["client"].post("/api/v1/clinical-skills/jobs/job_csk_missing/cancel").status_code == 404


def test_cancelling_a_finished_job_changes_nothing(harness: dict[str, Any]) -> None:
    job_id = harness["client"].post("/api/v1/clinical-skills/jobs", json=_job()).json()["jobId"]
    response = harness["client"].post(f"/api/v1/clinical-skills/jobs/{job_id}/cancel").json()
    assert response["status"] == "completed"


def test_rubric_validation(harness: dict[str, Any]) -> None:
    client = harness["client"]
    valid = client.post("/api/v1/clinical-skills/rubrics/validate", json=BLS).json()
    assert valid["valid"] is True
    assert valid["reference"] == "bls-adult-mannequin@v1"
    assert len(valid["contentHash"]) == 64
    invalid = client.post("/api/v1/clinical-skills/rubrics/validate", json={**BLS, "version": 0}).json()
    assert invalid["valid"] is False
    assert any(error.startswith("version") for error in invalid["errors"])


def test_rubric_templates(harness: dict[str, Any]) -> None:
    client = harness["client"]
    templates = client.get("/api/v1/clinical-skills/rubric-templates").json()
    assert {"name": "bls-adult-mannequin.v1", "skillKey": "bls-adult-mannequin", "title": BLS["title"], "version": 1} in templates
    template = client.get("/api/v1/clinical-skills/rubric-templates/bls-adult-mannequin.v1").json()
    assert template["skillKey"] == "bls-adult-mannequin"
    assert client.get("/api/v1/clinical-skills/rubric-templates/..").status_code == 404
    assert client.get("/api/v1/clinical-skills/rubric-templates/missing").status_code == 404
