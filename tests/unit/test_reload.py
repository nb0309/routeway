from __future__ import annotations

import time
from pathlib import Path

import pytest

from routeway import ConfigError, Routeway


def test_watch_reloads_new_alias(tmp_path: Path) -> None:
    path = tmp_path / "routeway.yaml"
    path.write_text(
        """
default_model: auto
models:
  one:
    target: openai/one
    base_url: http://localhost/v1
""",
        encoding="utf-8",
    )
    rw = Routeway.from_file(path, watch=True)
    try:
        path.write_text(
            """
default_model: auto
models:
  one:
    target: openai/one
    base_url: http://localhost/v1
  two:
    target: openai/two
    base_url: http://localhost/v1
""",
            encoding="utf-8",
        )
        deadline = time.time() + 3.0
        while time.time() < deadline:
            try:
                if rw.registry.get("two").alias == "two":
                    break
            except Exception:
                time.sleep(0.1)
        else:
            pytest.fail("watcher did not pick up the new alias")
    finally:
        rw.close()


def test_watch_bad_file_keeps_registry(tmp_path: Path) -> None:
    path = tmp_path / "routeway.yaml"
    path.write_text(
        """
default_model: auto
models:
  one:
    target: openai/one
    base_url: http://localhost/v1
""",
        encoding="utf-8",
    )
    rw = Routeway.from_file(path, watch=True)
    try:
        path.write_text("{ this is not: valid: yaml: [", encoding="utf-8")
        time.sleep(0.8)
        assert rw.registry.get("one").alias == "one"
        assert rw._watcher is not None
        assert rw._watcher.last_error is not None
        assert isinstance(rw._watcher.last_error, ConfigError)
    finally:
        rw.close()
