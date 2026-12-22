"""Unit tests for canonical path safety, credential-free DB config, and CLI path wrappers."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from documind import config, ocr, path_safety, preprocessing
from documind.api import accounts
from documind.api import main as api_main
from documind.data import prepare_invoices
from documind.inference import cheques, contracts, extractor
from documind.ocr import rapid, reconstruct
from documind.path_safety import safe_child_path, safe_path, validate_split
from documind.preprocessing import canonical
from documind.training import evaluate_ocr, train_ocr, train_receipts


def test_safe_path_allows_temp_and_extra_allowed_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    custom_root = tmp_path / "external_dataset"
    custom_root.mkdir()
    sample = custom_root / "sample.jpg"
    sample.write_bytes(b"ok")
    monkeypatch.setenv("DOCUMIND_ALLOWED_DIRS", f"{custom_root}{os.pathsep} ")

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


def test_safe_path_rejects_path_outside_allowed_roots(tmp_path: Path) -> None:
    # Arrange
    only = tmp_path / "only"
    only.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("no", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="outside allowed directories"):
        safe_path(outside, allowed_roots=(only,))


def test_safe_child_path_stays_inside_base_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange / Act
    ok = safe_child_path(tmp_path, "train", "images", "a.png")

    # Assert
    assert ok == (tmp_path / "train" / "images" / "a.png").resolve()
    with pytest.raises(ValueError):
        safe_child_path(tmp_path, "train", "..", "..", "outside.txt")

    # Simulate symlink/realpath escape outside base_dir
    escaped = tmp_path.parent / "escaped_dir" / "x.png"
    real_canonical = path_safety._canonical
    monkeypatch.setattr(path_safety, "_canonical", lambda p: escaped if "escape_me" in str(p) else real_canonical(p))
    with pytest.raises(ValueError, match="escapes base directory"):
        safe_child_path(tmp_path, "escape_me")


def test_validate_split_enforces_allowlist() -> None:
    # Arrange / Act / Assert
    assert validate_split("train") == "train"
    assert validate_split("val") == "val"
    assert validate_split("test") == "test"
    with pytest.raises(ValueError, match="Invalid dataset split"):
        validate_split("../train")


def test_resolve_database_url_has_no_hardcoded_or_passwordless_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    for key in ("DATABASE_URL", "DOCUMIND_DATABASE_URL", "POSTGRES_USER", "POSTGRES_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config, "_DB", {"host": "localhost", "port": 5432, "name": "documind"})

    # Act
    url = config._resolve_database_url()

    # Assert
    assert url == ""
    assert "documind:documind" not in url

    # Arrange: user without password must still return empty string (no passwordless URI)
    monkeypatch.setenv("POSTGRES_USER", "alice")
    # Act / Assert
    assert config._resolve_database_url() == ""


def test_resolve_database_url_honors_explicit_yaml_and_component_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: explicit DATABASE_URL
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db.example:5432/app")
    assert config._resolve_database_url() == "postgresql://u:p@db.example:5432/app"

    # Arrange: DOCUMIND_DATABASE_URL fallback
    monkeypatch.delenv("DATABASE_URL")
    monkeypatch.setenv("DOCUMIND_DATABASE_URL", "postgresql://u2:p2@db2.example:5432/app2")
    assert config._resolve_database_url() == "postgresql://u2:p2@db2.example:5432/app2"

    # Arrange: YAML url fallback
    monkeypatch.delenv("DOCUMIND_DATABASE_URL")
    monkeypatch.setattr(config, "_DB", {"url": " postgresql://uy:py@yaml-host:5432/db "})
    assert config._resolve_database_url() == "postgresql://uy:py@yaml-host:5432/db"

    # Arrange: component env vars
    monkeypatch.setattr(config, "_DB", {"host": "localhost", "port": 5432, "name": "documind"})
    monkeypatch.setenv("POSTGRES_USER", "alice")
    monkeypatch.setenv("POSTGRES_PASSWORD", "s3cret")
    monkeypatch.setenv("POSTGRES_HOST", "dbhost")
    monkeypatch.setenv("POSTGRES_PORT", "5433")
    monkeypatch.setenv("POSTGRES_DB", "mydb")
    assert config._resolve_database_url() == "postgresql://alice:s3cret@dbhost:5433/mydb"


def test_reconstruct_main_writes_validated_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    pic = tmp_path / "sample.png"
    out_dir = tmp_path / "out"
    arr = np.full((32, 48, 3), 255, dtype=np.uint8)
    Image.fromarray(arr).save(pic)
    fake_words = [{"text": "TOTAL", "x0": 0, "y0": 0, "x1": 20, "y1": 10}]
    monkeypatch.setattr(sys, "argv", ["reconstruct", str(pic), "--out", str(out_dir)])
    monkeypatch.setattr(preprocessing, "read_image", lambda p: arr)
    monkeypatch.setattr(canonical, "canonicalize", lambda img, doc: SimpleNamespace(image=img, steps=[]))
    monkeypatch.setattr(preprocessing, "preprocess", lambda img: SimpleNamespace(image=img, scale=1.0))
    monkeypatch.setattr(ocr, "run_ocr", lambda *a, **k: [{"text": "T0TAL"}])
    monkeypatch.setattr(reconstruct, "reconstruct_words", lambda *a, **k: fake_words)
    monkeypatch.setattr(reconstruct, "render_clean", lambda words, size: Image.new("RGB", size, "white"))
    monkeypatch.setattr(reconstruct, "summary", lambda: "")

    # Act
    reconstruct.main()

    # Assert
    for fname in ("1_canonical.png", "2_rebuilt.png", "3_side_by_side.png", "words.json"):
        assert (out_dir / fname).is_file()
    assert json.loads((out_dir / "words.json").read_text(encoding="utf-8")) == fake_words
    assert "Saved in" in capsys.readouterr().out


def test_cheques_main_validates_picture_and_outputs_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange: missing picture
    missing = tmp_path / "missing_cheque.jpg"
    monkeypatch.setattr(sys, "argv", ["cheques", str(missing)])
    with pytest.raises(SystemExit, match="File not found"):
        cheques.main()

    # Arrange: existing picture
    pic = tmp_path / "cheque.jpg"
    pic.write_bytes(b"fake")
    monkeypatch.setattr(sys, "argv", ["cheques", str(pic), "--json"])
    monkeypatch.setattr(cheques, "extract_cheque_bytes", lambda data, name, conf, lang: {"name": name, "ok": True})

    # Act
    cheques.main()

    # Assert
    assert json.loads(capsys.readouterr().out) == {"name": "cheque.jpg", "ok": True}


def test_contracts_main_validates_picture_and_outputs_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange: missing picture
    missing = tmp_path / "missing_contract.jpg"
    monkeypatch.setattr(sys, "argv", ["contracts", str(missing)])
    with pytest.raises(SystemExit, match="File not found"):
        contracts.main()

    # Arrange: existing picture
    pic = tmp_path / "contract.jpg"
    pic.write_bytes(b"fake")
    monkeypatch.setattr(sys, "argv", ["contracts", str(pic), "--json"])
    monkeypatch.setattr(contracts, "extract_contract_bytes", lambda data, name, conf, lang: {"name": name, "ok": True})

    # Act
    contracts.main()

    # Assert
    assert json.loads(capsys.readouterr().out) == {"name": "contract.jpg", "ok": True}


def test_train_receipts_evaluate_and_run_cli_use_safe_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text("path: .\nval: val/images\n", encoding="utf-8")
    report_path = tmp_path / "report.json"

    class _FakeBox:
        mp = 0.9
        mr = 0.9
        map50 = 0.95
        map = 0.85
        ap_class_index = [0]

        def class_result(self, i: int):
            return (0.9, 0.9, 0.95, 0.85)

    class _FakeYOLO:
        names = {0: "total"}

        def __init__(self, weights: str) -> None:
            self.weights = weights

        def val(self, **kwargs):
            return SimpleNamespace(box=_FakeBox())

    pf = train_receipts.Profile(data_yaml=yaml_path, model_out=tmp_path / "m.pt", report_path=report_path)
    monkeypatch.setattr(train_receipts, "_yolo", lambda: _FakeYOLO)
    monkeypatch.setattr(train_receipts, "found_rates", lambda *a, **k: {"total": {"found_rate": 1.0}})

    # Act
    rows = train_receipts.evaluate(pf.model_out, yaml_path, imgsz=640, profile=pf)

    # Assert
    assert report_path.is_file()
    assert any(r["class"] == "ALL" and r["split"] == "val" for r in rows)

    # Arrange: run_cli --eval-only
    seen: list[Path] = []
    monkeypatch.setattr(sys, "argv", ["train_receipts", "--eval-only", "--data", str(yaml_path)])
    monkeypatch.setattr(train_receipts, "evaluate", lambda w, d, imgsz, dev, profile=None: seen.append(d) or rows)
    monkeypatch.setattr(train_receipts, "print_rows", lambda r: None)
    monkeypatch.setattr(train_receipts, "print_verdict", lambda *a, **k: None)

    # Act
    train_receipts.run_cli(pf)

    # Assert
    assert seen == [yaml_path.resolve()]


def test_evaluate_ocr_main_validates_paths_and_handles_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    monkeypatch.setattr(
        sys, "argv", ["evaluate_ocr", "--data", str(tmp_path), "--model", str(tmp_path), "--split", "test"]
    )
    monkeypatch.setattr(evaluate_ocr, "sample_rows", lambda root, split, n: [])

    # Act / Assert
    with pytest.raises(SystemExit, match="No test crops"):
        evaluate_ocr.main()


def test_train_ocr_and_main_validate_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: empty crops dir raises SystemExit inside train()
    with pytest.raises(SystemExit, match="No crops in"):
        train_ocr.train(tmp_path, tmp_path / "out", log_path=tmp_path / "log.json")

    # Arrange: main() passes canonical paths
    captured: dict[str, Path] = {}

    def _fake_train(root, out, *args, **kwargs):
        captured["root"] = root
        captured["out"] = out
        return {"best_cer": 0.0, "history": []}

    monkeypatch.setattr(sys, "argv", ["train_ocr", "--data", str(tmp_path), "--out", str(tmp_path / "model")])
    monkeypatch.setattr(train_ocr, "train", _fake_train)

    # Act
    train_ocr.main()

    # Assert
    assert captured["root"] == tmp_path.resolve()
    assert captured["out"] == (tmp_path / "model").resolve()


def test_prepare_invoices_main_passes_safe_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    fatura = tmp_path / "FATURA"
    raw_out = tmp_path / "raw_out"
    seen: dict[str, Path] = {}
    monkeypatch.setattr(sys, "argv", ["prepare_invoices", "--fatura", str(fatura), "--raw-out", str(raw_out)])
    monkeypatch.setattr(
        prepare_invoices,
        "convert",
        lambda src, dst, *a, **k: seen.update({"src": src, "dst": dst}) or ["TOTAL"],
    )
    monkeypatch.setattr(prepare_invoices, "_main", lambda **k: None)

    # Act
    prepare_invoices.main()

    # Assert
    assert seen == {"src": fatura.resolve(), "dst": raw_out.resolve()}


def test_api_lifespan_closes_db_on_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    events: list[str] = []
    monkeypatch.setattr(accounts, "init_db", lambda: events.append("init"))
    monkeypatch.setattr(accounts, "close_db", lambda: events.append("close"))

    # Act
    with TestClient(api_main.create_app()) as client:
        assert client.get("/health").status_code == 200

    # Assert
    assert events == ["init", "close"]


def test_extractor_rapid_makers_handles_unit_and_scaled_factors(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    img = np.full((20, 30, 3), 255, dtype=np.uint8)
    calls: list[tuple[tuple[int, ...], float]] = []
    monkeypatch.setattr(rapid, "run_rapid", lambda im, scale=1.0: calls.append((im.shape, scale)) or [])
    makers = extractor.FieldExtractor._rapid_makers(
        SimpleNamespace(_RAPID_SCALES=extractor.FieldExtractor._RAPID_SCALES), img
    )

    # Act: makers[1] is k=1.5 (resized), makers[2] is k=1.0 (unresized + sharpened)
    makers[1]()
    makers[2]()

    # Assert
    assert calls[0] == ((30, 45, 3), 1.5)
    assert calls[1] == ((20, 30, 3), 1.0)
