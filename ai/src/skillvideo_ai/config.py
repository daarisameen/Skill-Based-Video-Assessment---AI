"""Configuration for the clinical-skills pipeline, read lazily from settings.

Model choices are ``provider:model`` strings, set with ``CLINICAL_SKILLS_VISION_MODEL`` (vision passes and the
language model that reads checklists, matches speech and drafts feedback) and ``CLINICAL_SKILLS_SPEECH_MODEL``:

- ``google:<model>``      Gemini API with ``GOOGLE_API_KEY`` (the default)
- ``vertex:<model>``      Gemini on Vertex AI in ``CLINICAL_SKILLS_VERTEX_PROJECT`` / ``CLINICAL_SKILLS_VERTEX_LOCATION``;
  when Vertex AI is not set up, the Gemini API with the same model stands in
- ``selfhosted:<model>``  OpenAI-compatible endpoint, e.g. vLLM serving Qwen3-VL or Cosmos Reason 2
- ``whisper:<size>``      local Whisper (speech only)
- ``none`` (or an empty value)  switch the modality off; leave the variable unset for the default
"""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_VISION_MODEL = "google:gemini-3.5-flash"
DEFAULT_SPEECH_MODEL = "google:gemini-3.5-flash"
DEFAULT_CONTAINER = "clinical-skills"


@dataclass(frozen=True)
class ModelChoice:
    """A parsed ``provider:model`` choice."""

    provider: str
    model: str

    @classmethod
    def parse(cls, value: str | None) -> ModelChoice:
        """Parse ``provider:model``; empty or ``none`` switches the modality off."""
        text = (value or "").strip()
        if not text or text.lower() == "none":
            return cls(provider="none", model="")
        provider, _, model = text.partition(":")
        return cls(provider=provider.strip().lower(), model=model.strip())

    def __str__(self) -> str:
        """``provider:model``, or ``none``."""
        return "none" if self.provider == "none" else f"{self.provider}:{self.model}"


@dataclass(frozen=True)
class ClinicalSkillsConfig:
    """Everything the pipeline needs from the environment."""

    vision: ModelChoice = field(default_factory=lambda: ModelChoice.parse(DEFAULT_VISION_MODEL))
    speech: ModelChoice = field(default_factory=lambda: ModelChoice.parse(DEFAULT_SPEECH_MODEL))
    vertex_project: str = ""
    vertex_location: str = "us-central1"
    google_api_key: str = ""
    self_hosted_url: str = ""
    self_hosted_api_key: str = ""
    blob_container: str = DEFAULT_CONTAINER
    hand_model_path: str = ""
    max_concurrent_jobs: int = 1
    inspection_runs: int = 3
    step_finding_fps: float = 2.0
    step_inspection_fps: float = 10.0
    # Steps pass A did not find are looked for again over the whole recording when it is at most this long (0: never).
    recheck_max_s: float = 300.0
    model_timeout_s: float = 120.0


def load_config() -> ClinicalSkillsConfig:
    """Build the configuration from settings; imported lazily so tests need no environment."""
    from skillvideo_ai.settings import get_settings

    settings = get_settings()
    return ClinicalSkillsConfig(
        vision=ModelChoice.parse(settings.CLINICAL_SKILLS_VISION_MODEL),
        speech=ModelChoice.parse(settings.CLINICAL_SKILLS_SPEECH_MODEL),
        vertex_project=settings.CLINICAL_SKILLS_VERTEX_PROJECT,
        vertex_location=settings.CLINICAL_SKILLS_VERTEX_LOCATION or "us-central1",
        google_api_key=settings.GOOGLE_API_KEY or "",
        self_hosted_url=settings.CLINICAL_SKILLS_SELF_HOSTED_URL,
        self_hosted_api_key=settings.CLINICAL_SKILLS_SELF_HOSTED_API_KEY,
        blob_container=settings.CLINICAL_SKILLS_CONTAINER or DEFAULT_CONTAINER,
        hand_model_path=settings.CLINICAL_SKILLS_HAND_MODEL_PATH,
        max_concurrent_jobs=max(1, settings.CLINICAL_SKILLS_MAX_CONCURRENT_JOBS),
    )
