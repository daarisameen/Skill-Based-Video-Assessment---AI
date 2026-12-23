"""Settings, read from the process environment and then from the repository's ``.env`` file.

Environment variables win over ``<repo>/.env``. The main entry is ``GOOGLE_API_KEY``; everything else has a default
that works on one machine. Relative paths are taken from the repository folder. Nothing here is required to import the
package, so tests need no environment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AI_DIR = Path(__file__).resolve().parents[2]
"""The ``ai/`` folder of the repository."""
REPO_DIR = AI_DIR.parent
DEFAULT_MODEL = "google:gemini-3.5-flash"


def _in_repo(path: Path) -> Path:
    path = path.expanduser()
    return path if path.is_absolute() else (REPO_DIR / path).resolve()


class Settings(BaseSettings):
    """Everything the service and the command line read from their environment."""

    model_config = SettingsConfigDict(env_file=REPO_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    # Models: "google:<model>" (Gemini API with GOOGLE_API_KEY), "vertex:<model>", "selfhosted:<model>",
    # "whisper:<size>" (speech only) or "none".
    GOOGLE_API_KEY: str = Field(default="", description="Gemini API key")
    CLINICAL_SKILLS_VISION_MODEL: str = Field(default=DEFAULT_MODEL, description="Vision and language model as provider:model")
    CLINICAL_SKILLS_SPEECH_MODEL: str = Field(default=DEFAULT_MODEL, description="Speech model as provider:model")
    CLINICAL_SKILLS_VERTEX_PROJECT: str = Field(default="", description="Google Cloud project for vertex: models")
    CLINICAL_SKILLS_VERTEX_LOCATION: str = Field(default="us-central1", description="Vertex AI location for vertex: models")
    CLINICAL_SKILLS_SELF_HOSTED_URL: str = Field(default="", description="OpenAI-compatible endpoint for selfhosted: models")
    CLINICAL_SKILLS_SELF_HOSTED_API_KEY: str = Field(default="", description="API key for the self-hosted endpoint")
    CLINICAL_SKILLS_HAND_MODEL_PATH: str = Field(default="", description="Optional MediaPipe hand-landmark model for the hands-in-frame check")
    CLINICAL_SKILLS_MAX_CONCURRENT_JOBS: int = Field(default=1, description="Recordings processed at the same time")

    # Where things are kept: <DATA_DIR>/skills, <DATA_DIR>/runs and the media folder.
    DATA_DIR: Path = Field(default=Path("data"), description="Skills, runs and (by default) media")
    MEDIA_ROOT: Path | None = Field(default=None, description="Media folder; <DATA_DIR>/media when unset")
    CLINICAL_SKILLS_CONTAINER: str = Field(default="clinical-skills", description="The only container (folder) jobs read and write")
    STORAGE_BACKEND: Literal["local", "azure"] = Field(default="local", description="local folder (default) or Azure Blob Storage for the raw pipeline API")
    AZURE_STORAGE_CONNECTION_STRING: str = Field(default="", description="Connection string when STORAGE_BACKEND=azure")

    # The web app: built files served at / when they exist, and the dev server's origin for CORS.
    WEB_DIST: Path = Field(default=Path("web/dist"), description="Built web app, served at / when it exists")
    WEB_ORIGIN: str = Field(default="http://localhost:5180", description="Origin of the web dev server (CORS)")
    HOST: str = Field(default="127.0.0.1", description="Address `skillvideo serve` binds to")
    PORT: int = Field(default=8180, description="Port `skillvideo serve` listens on")

    @model_validator(mode="after")
    def _paths(self) -> Settings:
        self.DATA_DIR = _in_repo(self.DATA_DIR)
        self.MEDIA_ROOT = _in_repo(self.MEDIA_ROOT) if self.MEDIA_ROOT else self.DATA_DIR / "media"
        self.WEB_DIST = _in_repo(self.WEB_DIST)
        return self

    @property
    def media_root(self) -> Path:
        """The media folder (always set after validation)."""
        return self.MEDIA_ROOT or self.DATA_DIR / "media"


_CACHE: dict[str, tuple[float | None, Settings]] = {}


def _env_file_stamp() -> float | None:
    """When the ``.env`` file was last changed (None when there is none or it is not used)."""
    env_file = Settings.model_config.get("env_file")
    if not env_file:
        return None
    try:
        return Path(str(env_file)).stat().st_mtime
    except OSError:
        return None


def get_settings() -> Settings:
    """The settings, read again whenever ``<repo>/.env`` changes, so a key added there works without a restart."""
    stamp = _env_file_stamp()
    cached = _CACHE.get("settings")
    if cached is None or cached[0] != stamp:
        cached = (stamp, Settings())
        _CACHE["settings"] = cached
    return cached[1]


get_settings.cache_clear = _CACHE.clear  # type: ignore[attr-defined]
