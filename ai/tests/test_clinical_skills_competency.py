"""Competency mappings: the model checks that each code's own text describes the skill it is mapped to."""

# ruff: noqa: ARG002 - fakes keep the signatures of the interfaces they replace

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from skillvideo_ai import api
from skillvideo_ai.adapters import ModelCallError, UsageRecord
from skillvideo_ai.competency import COMPETENCY_CHECK_STAGE, CompetencyItem, CompetencyVerdict, check_competencies
from skillvideo_ai.config import ClinicalSkillsConfig, ModelChoice
from skillvideo_ai.privacy import Placement
from skillvideo_ai.prompts import COMPETENCY_CHECK_SYSTEM, COMPETENCY_CHECK_VERSION

IV = CompetencyItem("iv", "Paediatric IV cannulation", "PE24.16", "To access a vein for IV administration of medication/fluids in a child", "CBME 2019")
NG = CompetencyItem("ng", "Paediatric IV cannulation", "PE24.17", "Perform nasogastric tube insertion in a child", "CBME 2019")
BLANK = CompetencyItem("blank", "Adult BLS", "IM1.30", "  ", "CBME 2024")


class FakeLanguage:
    """Answers ``answer``, or raises ``error``; keeps each call's stage, system text and prompt."""

    name = "google:fake-language"
    placement = Placement("google", "global", self_hosted=False)

    def __init__(self, answer: dict[str, Any] | None = None, *, error: BaseException | None = None) -> None:
        self.answer = answer
        self.error = error
        self.calls: list[tuple[str, str, str]] = []

    async def complete_json(self, stage: str, system: str, prompt: str, schema: type[BaseModel], attachment: tuple[bytes, str] | None = None) -> tuple[Any, UsageRecord]:
        self.calls.append((stage, system, prompt))
        if self.error is not None:
            raise self.error
        return schema.model_validate(self.answer), UsageRecord(stage, "google", "fake", 400, 80, 0.5)


def _check(language: FakeLanguage | None, items: list[CompetencyItem]) -> tuple[list[CompetencyVerdict], str | None, list[UsageRecord]]:
    usages: list[UsageRecord] = []

    async def record(usage: UsageRecord) -> None:
        usages.append(usage)

    verdicts, model = asyncio.run(check_competencies(language, items, record))
    return verdicts, model, usages


ANSWER = {
    "results": [
        {"key": "ng", "verdict": "different", "reason": "PE24.17 is about a nasogastric tube,\n not a vein."},
        {"key": "iv", "verdict": "matches", "reason": "Both are about putting a cannula in a child's vein."},
        {"key": "iv", "verdict": "different", "reason": "A second answer for the same key is ignored."},
        {"key": "made-up", "verdict": "matches", "reason": "Keys that were not asked about are ignored."},
    ]
}


def test_each_mapping_gets_the_models_verdict_in_the_order_asked() -> None:
    language = FakeLanguage(ANSWER)
    verdicts, model, usages = _check(language, [IV, NG, BLANK])
    assert verdicts == [
        CompetencyVerdict("iv", "matches", "Both are about putting a cannula in a child's vein."),
        CompetencyVerdict("ng", "different", "PE24.17 is about a nasogastric tube, not a vein."),
        CompetencyVerdict("blank", "unsure", "The curriculum has no text for this code, so it could not be compared with the skill."),
    ]
    assert model == "google:fake-language"
    assert [usage.stage for usage in usages] == [COMPETENCY_CHECK_STAGE]
    stage, system, prompt = language.calls[0]
    assert (stage, system) == (COMPETENCY_CHECK_STAGE, COMPETENCY_CHECK_SYSTEM)
    # The code is compared with its own text in the curriculum version given; a code without text is not sent.
    assert '"code": "PE24.16"' in prompt
    assert '"competency": "To access a vein for IV administration of medication/fluids in a child"' in prompt
    assert '"curriculum": "CBME 2019"' in prompt
    assert "IM1.30" not in prompt


def test_a_mapping_the_model_leaves_out_is_unchecked() -> None:
    verdicts, model, _ = _check(FakeLanguage({"results": [{"key": "iv", "verdict": "matches", "reason": "Same task."}]}), [IV, NG])
    assert [(v.key, v.verdict) for v in verdicts] == [("iv", "matches"), ("ng", "unchecked")]
    assert model == "google:fake-language"


@pytest.mark.parametrize("language", [None, FakeLanguage(error=ModelCallError("Gemini competency_check failed: 429 RESOURCE_EXHAUSTED", unavailable=True))])
def test_without_a_working_model_every_mapping_is_left_unchecked(language: FakeLanguage | None) -> None:
    verdicts, model, usages = _check(language, [IV, BLANK])
    assert [(v.key, v.verdict) for v in verdicts] == [("iv", "unchecked"), ("blank", "unsure")]
    assert verdicts[0].reason == "The AI could not check this mapping just now."
    assert (model, usages) == (None, [])


def test_only_codes_without_text_need_no_model_call() -> None:
    language = FakeLanguage(ANSWER)
    verdicts, model, _ = _check(language, [BLANK])
    assert [(v.key, v.verdict) for v in verdicts] == [("blank", "unsure")]
    assert (model, language.calls) == (None, [])


# --- The endpoint -----------------------------------------------------------------------------


URL = "/api/v1/clinical-skills/competencies/check"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, FastAPI]:
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    app.dependency_overrides[api.get_feedback_language_model] = lambda: FakeLanguage(ANSWER)
    app.state.usages = []

    async def record(usage: UsageRecord) -> None:
        app.state.usages.append(usage)

    monkeypatch.setattr(api, "log_model_usage", record)
    return TestClient(app), app


def _items(*items: CompetencyItem) -> list[dict[str, str]]:
    return [{"key": i.key, "skill": i.skill, "code": i.code, "description": i.description, "curriculum": i.curriculum} for i in items]


def test_endpoint_returns_a_verdict_per_mapping(client: tuple[TestClient, FastAPI]) -> None:
    http, app = client
    response = http.post(URL, json={"items": _items(IV, NG)})
    assert response.status_code == 200, response.text
    assert response.json() == {
        "results": [
            {"key": "iv", "verdict": "matches", "reason": "Both are about putting a cannula in a child's vein."},
            {"key": "ng", "verdict": "different", "reason": "PE24.17 is about a nasogastric tube, not a vein."},
        ],
        "model": "google:fake-language",
        "promptVersion": COMPETENCY_CHECK_VERSION,
    }
    assert [usage.stage for usage in app.state.usages] == [COMPETENCY_CHECK_STAGE]


def test_endpoint_without_a_model_still_answers(client: tuple[TestClient, FastAPI]) -> None:
    http, app = client
    del app.dependency_overrides[api.get_feedback_language_model]
    app.dependency_overrides[api.get_clinical_skills_config] = lambda: ClinicalSkillsConfig(vision=ModelChoice.parse("none"))
    response = http.post(URL, json={"items": _items(IV)})
    assert response.status_code == 200, response.text
    assert (response.json()["results"][0]["verdict"], response.json()["model"]) == ("unchecked", None)


def test_endpoint_checks_its_input(client: tuple[TestClient, FastAPI]) -> None:
    http, app = client
    assert http.post(URL, json={"items": []}).status_code == 422
    assert http.post(URL, json={"items": _items(IV) * 61}).status_code == 422
    assert app.state.usages == []
