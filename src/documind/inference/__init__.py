"""Document extraction services, YOLO/rule pipelines, and export formatters."""

from __future__ import annotations

from typing import Any

from .interfaces import BaseDocumentExtractor, DocumentExtractionService, DocumentExtractor, DocumentTypeRouter

_LAZY_SERVICE_ATTRS = frozenset({"CSV_NAMES", "DocumentService", "LABELS"})


def __getattr__(name: str) -> Any:
    """Lazy-load ``service`` exports so UI-only imports avoid heavy CV/OCR backends."""
    if name in _LAZY_SERVICE_ATTRS:
        from . import service

        return getattr(service, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BaseDocumentExtractor",
    "CSV_NAMES",
    "DocumentExtractionService",
    "DocumentExtractor",
    "DocumentService",
    "DocumentTypeRouter",
    "LABELS",
]
