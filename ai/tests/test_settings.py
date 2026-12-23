"""Settings are read again when ``.env`` changes, so a key added there works without a restart."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

from skillvideo_ai.settings import Settings, get_settings

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _touch_later(path: Path) -> None:
    """Move the file's change time forward, so the change is seen even where file times are coarse."""
    later = time.time() + 5
    os.utime(path, (later, later))


def test_a_key_added_to_the_env_file_is_used_without_a_restart(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("GOOGLE_API_KEY=\n", encoding="utf-8")
    monkeypatch.setitem(Settings.model_config, "env_file", env)
    get_settings.cache_clear()
    assert get_settings().GOOGLE_API_KEY == ""

    env.write_text("GOOGLE_API_KEY=test-key\n", encoding="utf-8")
    _touch_later(env)

    assert get_settings().GOOGLE_API_KEY == "test-key"


def test_settings_are_read_once_while_the_env_file_is_unchanged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("GOOGLE_API_KEY=test-key\n", encoding="utf-8")
    monkeypatch.setitem(Settings.model_config, "env_file", env)
    get_settings.cache_clear()

    assert get_settings() is get_settings()


def test_a_missing_env_file_gives_the_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(Settings.model_config, "env_file", tmp_path / "no-such.env")
    get_settings.cache_clear()

    assert get_settings().GOOGLE_API_KEY == ""
