"""Input data validation unit tests (Arrange -> Act -> Assert)."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from documind.api import accounts, main as api_main
from documind.inference import cheques, contract_text, contracts, invoice_yolo, receipts, router, service
from documind.inference.receipts import _open_receipt_image
from documind.preprocessing.image import decode_image
from documind.preprocessing.pdf import pdf_to_images


def _blank_png_bytes(width: int = 800, height: int = 1130) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def api_client():
    # Arrange
    app = api_main.create_app(
        document_service=service.DocumentService(),
        history_recorder=lambda user, result, ms, data: None,
    )
    return TestClient(app)


@pytest.mark.parametrize("filename", ["empty.png", "empty.jpg", "empty.pdf"])
def test_empty_file_upload_returns_400(api_client: TestClient, filename: str) -> None:
    # Arrange
    empty_payload = {"file": (filename, b"", "image/png")}

    # Act
    response = api_client.post("/extract", params={"doc_type": "receipt"}, files=empty_payload)

    # Assert
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_direct_decoders_reject_empty_and_corrupted_bytes() -> None:
    # Arrange
    empty_bytes = b""
    corrupt_img = b"\x89PNG\r\n\x1a\ncorrupted-truncated-data"
    corrupt_pdf = b"%PDF-1.4\n1 0 obj\n<< /Broken >>\n%%EOF"

    # Act & Assert
    with pytest.raises(ValueError, match="Empty"):
        decode_image(empty_bytes)
    with pytest.raises(ValueError, match="Empty"):
        pdf_to_images(empty_bytes)
    with pytest.raises(ValueError, match="Empty"):
        _open_receipt_image(empty_bytes, "empty.png")
    with pytest.raises(ValueError, match="Unreadable image"):
        decode_image(corrupt_img)
    with pytest.raises(ValueError, match="Unreadable PDF"):
        pdf_to_images(corrupt_pdf)
    with pytest.raises(ValueError, match="Unreadable image"):
        _open_receipt_image(corrupt_img, "bad.png")


@pytest.mark.parametrize(
    ("filename", "payload", "content_type"),
    [
        ("corrupt.png", b"\x89PNG\r\n\x1a\ntruncated", "image/png"),
        ("corrupt.jpg", b"\xff\xd8\xff\xe0not-a-jpeg", "image/jpeg"),
        ("garbage.webp", b"totally-not-an-image-payload-1234", "image/webp"),
        ("broken.pdf", b"%PDF-1.4\n%%corrupted-stream", "application/pdf"),
    ],
)
def test_corrupted_image_or_pdf_bytes_return_422_without_crashing(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    payload: bytes,
    content_type: str,
) -> None:
    # Arrange
    monkeypatch.setattr(receipts, "model_available", lambda path=receipts.MODEL_PATH: True)

    # Act
    response = api_client.post(
        "/extract",
        params={"doc_type": "receipt"},
        files={"file": (filename, payload, content_type)},
    )

    # Assert
    assert response.status_code == 422
    assert "unreadable" in response.json()["detail"].lower()


@pytest.mark.parametrize(
    ("filename", "content_type"),
    [
        ("payload.exe", "application/octet-stream"),
        ("notes.txt", "image/png"),
        ("archive.zip", "image/jpeg"),
        ("table.csv", "image/png"),
        ("photo.jpg", "text/plain"),
        ("scan.png", "application/json"),
        ("malware.png", "application/x-msdownload"),
    ],
)
def test_unsupported_extension_or_mime_type_returns_422(
    api_client: TestClient,
    filename: str,
    content_type: str,
) -> None:
    # Arrange
    files = {"file": (filename, b"dummy-content", content_type)}

    # Act
    response = api_client.post("/extract", params={"doc_type": "receipt"}, files=files)

    # Assert
    assert response.status_code == 422
    assert "unsupported" in response.json()["detail"].lower()


def test_batch_extract_collects_corrupted_and_unsupported_files_as_structured_errors(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    monkeypatch.setattr(receipts, "model_available", lambda path=receipts.MODEL_PATH: True)
    files = [
        ("files", ("empty.png", b"", "image/png")),
        ("files", ("bad.txt", b"hello", "text/plain")),
        ("files", ("corrupt.png", b"not-a-real-png", "image/png")),
    ]

    # Act
    response = api_client.post("/extract/batch", params={"format": "json", "doc_type": "receipt"}, files=files)
    body = response.json()

    # Assert
    assert response.status_code == 200
    assert body["results"] == []
    assert len(body["errors"]) == 3
    assert [e["file"] for e in body["errors"]] == ["empty.png", "bad.txt", "corrupt.png"]


def test_blank_all_white_image_handles_gracefully_across_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    class _EmptyYolo:
        names = {0: "total"}
        overrides = {"imgsz": 640}

        def predict(self, *args, **kwargs):
            return [SimpleNamespace(boxes=[])]

    from documind.inference import cheque_text

    blank_bytes = _blank_png_bytes()
    monkeypatch.setattr(receipts, "load_model", lambda path=receipts.MODEL_PATH: _EmptyYolo())
    monkeypatch.setattr(receipts, "model_available", lambda path=receipts.MODEL_PATH: True)
    monkeypatch.setattr(cheques, "load_model", lambda path=cheques.MODEL_PATH: _EmptyYolo())
    monkeypatch.setattr(cheques, "model_available", lambda path=cheques.MODEL_PATH: True)
    monkeypatch.setattr(cheque_text, "run_ocr", lambda *args, **kwargs: [])
    monkeypatch.setattr(contracts, "load_model", lambda path=contracts.MODEL_PATH: _EmptyYolo())
    monkeypatch.setattr(contracts, "model_available", lambda path=contracts.MODEL_PATH: True)
    monkeypatch.setattr(contract_text, "run_ocr", lambda *args, **kwargs: [])
    monkeypatch.setattr(invoice_yolo, "model_available", lambda path=None: False)
    monkeypatch.setattr(router, "quick_text", lambda img, max_side=1400: "")

    app = api_main.create_app(
        document_service=service.DocumentService(),
        history_recorder=lambda user, result, ms, data: None,
    )
    client = TestClient(app)

    # Act
    receipt_res = client.post(
        "/extract", params={"doc_type": "receipt"}, files={"file": ("blank.png", blank_bytes, "image/png")}
    )
    cheque_res = client.post(
        "/extract", params={"doc_type": "cheque"}, files={"file": ("blank.png", blank_bytes, "image/png")}
    )
    contract_res = client.post(
        "/extract", params={"doc_type": "contract"}, files={"file": ("blank.png", blank_bytes, "image/png")}
    )

    # Assert
    for res, expected_type in ((receipt_res, "receipt"), (cheque_res, "cheque"), (contract_res, "contract")):
        assert res.status_code == 200
        data = res.json()
        assert data["doc_type"] == expected_type
        assert data["fields"] == []
        assert data["items"] == []
        assert data["row"]["file"] == "blank.png"


def test_invalid_api_payloads_and_oversized_upload_return_graceful_client_errors(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    valid_png = _blank_png_bytes(64, 64)

    # Act
    missing_file = api_client.post("/extract")
    bad_format = api_client.post(
        "/extract",
        params={"format": "xml"},
        files={"file": ("doc.png", valid_png, "image/png")},
    )
    bad_doc_type = api_client.post(
        "/extract",
        params={"doc_type": "passport"},
        files={"file": ("doc.png", valid_png, "image/png")},
    )
    monkeypatch.setattr(api_main, "MAX_UPLOAD_MB", 0)
    oversized = api_client.post("/extract", files={"file": ("big.png", valid_png, "image/png")})
    bad_register = api_client.post(
        "/auth/register",
        json={"name": "Alice", "email": "a@example.com", "password": "secret-pass", "role": "admin"},
    )
    api_client.app.dependency_overrides[accounts.current_user] = lambda: {"id": 1, "name": "Tester", "email": "t@x"}
    bad_history_id = api_client.get("/history/0")
    bad_review_status = api_client.get("/review", params={"status": "unknown"})

    # Assert
    assert missing_file.status_code == 422
    assert bad_format.status_code == 422
    assert bad_doc_type.status_code == 422
    assert oversized.status_code == 413
    assert bad_register.status_code == 422
    assert bad_history_id.status_code == 422
    assert bad_review_status.status_code == 422
