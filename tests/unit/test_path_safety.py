"""Unit tests for canonical path safety and credential-free database URL resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from documind import config
from documind.path_safety import safe_child_path, safe_path, validate_split


def test_safe_path_allows_temp_and_extra_allowed_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    custom_root = tmp_path / "external_dataset"
    custom_root.mkdir()
    sample = custom_root / "sample.jpg"
    sample.write_bytes(b"ok")
    monkeypatch.setenv("DOCUMIND_ALLOWED_DIRS", str(custom_root))

    # Act
    resolved = safe_path(sample)

    # Assert
    assert resolved == sample.resolve()


@pytest.mark.parametrize("bad_path", ["../secret.txt", "data/../../etc/passwd", "file\x00.png"])
def test_safe_path_rejects_traversal_and_nul_bytes(tmp_path: Path, bad_path: str) -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError):
        safe_path(bad_path, base_dir=tmp_path)


def test_safe_path_rejects_path_outside_base_dir(tmp_path: Path) -> None:
    # Arrange
    root = tmp_path / "allowed"
    root.mkdir()
    sibling = tmp_path / "allowed_other" / "evil.txt"
    sibling.parent.mkdir()
    sibling.write_text("no", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="escapes allowed base directory"):
        safe_path(sibling, base_dir=root)


def test_safe_child_path_stays_inside_base_dir(tmp_path: Path) -> None:
    # Arrange / Act
    ok = safe_child_path(tmp_path, "train", "images", "a.png")

    # Assert
    assert ok == (tmp_path / "train" / "images" / "a.png").resolve()
    with pytest.raises(ValueError):
        safe_child_path(tmp_path, "train", "..", "..", "outside.txt")


def test_validate_split_enforces_allowlist() -> None:
    # Arrange / Act / Assert
    assert validate_split("train") == "train"
    assert validate_split("val") == "val"
    assert validate_split("test") == "test"
    with pytest.raises(ValueError, match="Invalid dataset split"):
        validate_split("../train")


def test_resolve_database_url_has_no_hardcoded_password(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    for key in ("DATABASE_URL", "DOCUMIND_DATABASE_URL", "POSTGRES_USER", "POSTGRES_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config, "_DB", {"host": "localhost", "port": 5432, "name": "documind"})

    # Act
    url = config._resolve_database_url()

    # Assert
    assert url == "postgresql://localhost:5432/documind"
    assert "documind:documind" not in url


def test_resolve_database_url_honors_explicit_and_component_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db.example:5432/app")
    # Act / Assert
    assert config._resolve_database_url() == "postgresql://u:p@db.example:5432/app"

    # Arrange
    monkeypatch.delenv("DATABASE_URL")
    monkeypatch.delenv("DOCUMIND_DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_USER", "alice")
    monkeypatch.setenv("POSTGRES_PASSWORD", "s3cret")
    monkeypatch.setenv("POSTGRES_HOST", "dbhost")
    monkeypatch.setenv("POSTGRES_PORT", "5433")
    monkeypatch.setenv("POSTGRES_DB", "mydb")
    # Act / Assert
    assert config._resolve_database_url() == "postgresql://alice:s3cret@dbhost:5433/mydb"
