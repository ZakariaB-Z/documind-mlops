"""Unit tests for SOLID interfaces, OCP extractor registration, DIP FastAPI routes, and strict Pydantic schemas."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from documind.api import create_app, get_document_service, get_history_recorder
from documind.inference import BaseDocumentExtractor, DocumentExtractionService, DocumentExtractor, DocumentService
from documind.ocr import CropTextRecognizer, NBestCropRecognizer


class _DummyRecognizer:
    def read(self, images: list[Image.Image], batch_size: int = 32) -> list[str]:
        return ["ok"] * len(images)


class _DummyNBestRecognizer(_DummyRecognizer):
    def read_nbest(self, image: Image.Image, n: int = 5) -> list[str]:
        return ["ok"]


class _IdCardExtractor(BaseDocumentExtractor):
    doc_type = "id_card"
    csv_filename = "id_cards.csv"

    def is_available(self) -> bool:
        return True

    def get_columns(self) -> list[str]:
        return ["file", "FULL_NAME", "ID_NUMBER"]

    def extract_bytes(self, data: bytes, filename: str = "document") -> dict[str, Any]:
        return {
            "file": filename,
            "fields": [
                {"label": "FULL_NAME", "text": "Salma Idrissi", "confidence": 0.99, "bbox": [0, 0, 10, 10], "page": 1}
            ],
            "items": [],
            "warnings": [],
            "row": {"file": filename, "FULL_NAME": "Salma Idrissi", "ID_NUMBER": "AB123456"},
            "columns": self.get_columns(),
        }


def test_ocr_protocols_segregate_standard_and_nbest_recognizers():
    std = _DummyRecognizer()
    nbest = _DummyNBestRecognizer()
    assert isinstance(std, CropTextRecognizer)
    assert not isinstance(std, NBestCropRecognizer)
    assert isinstance(nbest, CropTextRecognizer)
    assert isinstance(nbest, NBestCropRecognizer)


def test_document_service_supports_ocp_extractor_registration():
    svc = DocumentService(extractors={"id_card": _IdCardExtractor()}, router_fn=lambda d, f, a: {"doc_type": "id_card"})
    assert isinstance(svc, DocumentExtractionService)
    assert isinstance(_IdCardExtractor(), DocumentExtractor)
    assert svc.available() == {"id_card": True}

    res = svc.extract(b"img", "card.png", doc_type="auto")
    assert res["doc_type"] == "id_card"
    assert res["doc_type_source"] == "auto"

    csvs = svc.csv_files([res])
    assert list(csvs) == ["id_cards.csv"]
    assert "Salma Idrissi" in csvs["id_cards.csv"].decode("utf-8-sig")


def test_fastapi_dependency_inversion_and_strict_pydantic_validation():
    recorded: list[tuple[Any, str, int]] = []
    injected_svc = DocumentService(extractors={"id_card": _IdCardExtractor()})
    test_app = create_app(
        document_service=injected_svc,
        history_recorder=lambda user, result, ms, data: recorded.append((user, result["doc_type"], len(data or b""))),
    )
    client = TestClient(test_app)

    model_res = client.get("/model")
    assert model_res.status_code == 200
    assert model_res.json()["models"] == {"id_card": True}
    assert model_res.json()["types"]["id_card"]["csv"] == "id_cards.csv"

    ext_res = client.post("/extract", params={"doc_type": "id_card"}, files={"file": ("id.png", b"bytes", "image/png")})
    assert ext_res.status_code == 200
    assert ext_res.json()["row"]["ID_NUMBER"] == "AB123456"
    assert recorded == [(None, "id_card", 5)]

    # FastAPI dependency_overrides replaces providers cleanly
    overridden: list[str] = []
    test_app.dependency_overrides[get_document_service] = lambda: DocumentService(
        extractors={"id_card": _IdCardExtractor()}
    )
    test_app.dependency_overrides[get_history_recorder] = lambda: (lambda u, r, m, d: overridden.append(r["file"]))
    assert (
        client.post(
            "/extract", params={"doc_type": "id_card"}, files={"file": ("x.png", b"1", "image/png")}
        ).status_code
        == 200
    )
    assert overridden == ["x.png"]

    # Strict Pydantic extra="forbid" rejects unknown fields with 422
    bad_login = client.post("/auth/login", json={"email": "a@b.com", "password": "secret", "unexpected": 1})
    assert bad_login.status_code == 422
