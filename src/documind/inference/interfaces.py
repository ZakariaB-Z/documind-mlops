"""Abstract document extractor, router, and service contracts (OCP / LSP / ISP / DIP)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class DocumentExtractor(Protocol):
    """Inference-only contract implemented by every document-type extractor."""

    doc_type: str
    csv_filename: str

    def is_available(self) -> bool:
        """Return whether the underlying detector/model artifacts are installed."""
        ...

    def get_columns(self) -> list[str]:
        """Return the ordered CSV export columns for this document type."""
        ...

    def extract_bytes(self, data: bytes, filename: str = "document") -> dict[str, Any]:
        """Extract structured fields, line items, checks, and CSV row from bytes."""
        ...


class BaseDocumentExtractor(ABC):
    """Abstract base class enforcing the inference-only extractor contract."""

    doc_type: str
    csv_filename: str

    @abstractmethod
    def is_available(self) -> bool:
        """Return whether the underlying detector/model artifacts are installed."""

    @abstractmethod
    def get_columns(self) -> list[str]:
        """Return the ordered CSV export columns for this document type."""

    @abstractmethod
    def extract_bytes(self, data: bytes, filename: str = "document") -> dict[str, Any]:
        """Extract structured fields, line items, checks, and CSV row from bytes."""


@runtime_checkable
class DocumentTypeRouter(Protocol):
    """Protocol for routing raw document bytes to an available document type."""

    def __call__(
        self,
        data: bytes,
        filename: str = "document",
        available: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Classify document bytes among ``available`` types."""
        ...


@runtime_checkable
class DocumentExtractionService(Protocol):
    """Service-layer facade injected into FastAPI routes via Dependency Inversion."""

    def available(self) -> dict[str, bool]:
        """Map each registered document type to its availability boolean."""
        ...

    @property
    def invoice_loaded(self) -> bool:
        """Return whether the lazy invoice extractor has been instantiated."""
        ...

    def invoice(self) -> Any:
        """Return the invoice extractor instance."""
        ...

    def columns(self, doc_type: str) -> list[str]:
        """Return CSV export columns for ``doc_type``."""
        ...

    def extract(self, data: bytes, filename: str = "document", doc_type: str = "auto") -> dict[str, Any]:
        """Route (if ``auto``) and extract fields/items/checks from document bytes."""
        ...

    def to_csv(self, doc_type: str, results: list[dict[str, Any]]) -> bytes:
        """Serialize extraction results of a single ``doc_type`` to CSV bytes."""
        ...

    def csv_files(self, results: list[dict[str, Any]]) -> dict[str, bytes]:
        """Group mixed extraction results into one CSV byte payload per document type."""
        ...


__all__ = [
    "BaseDocumentExtractor",
    "DocumentExtractionService",
    "DocumentExtractor",
    "DocumentTypeRouter",
]
