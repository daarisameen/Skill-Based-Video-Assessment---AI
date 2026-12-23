"""Every test runs without the repository's ``.env`` or the shell's keys, with its data in a temporary folder."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from skillvideo_ai.settings import Settings, get_settings

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Settings from defaults only: no key, ``DATA_DIR`` under ``tmp_path``, no built web app."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in Settings.model_fields:
        monkeypatch.delenv(name, raising=False)
    data = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setenv("WEB_DIST", str(tmp_path / "web-dist"))
    get_settings.cache_clear()
    yield data
    get_settings.cache_clear()
