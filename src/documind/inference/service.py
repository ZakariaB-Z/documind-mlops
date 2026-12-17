"""Unified document extraction facade (OCP / LSP / DIP) with one CSV per document type."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from . import router
from .export import rows_to_csv
from .extractor import FieldExtractor, ModelNotFound
from .interfaces import BaseDocumentExtractor, DocumentExtractor, DocumentTypeRouter

CSV_NAMES: dict[str, str] = {
    "invoice": "invoices.csv",
    "receipt": "receipts.csv",
    "cheque": "cheques.csv",
    "contract": "contracts.csv",
}
LABELS: dict[str, str] = {
    "invoice": "Invoice",
    "receipt": "Receipt",
    "cheque": "Cheque",
    "contract": "Contract",
}
TRAIN_CMD: dict[str, str] = {
    "invoice": "python -m documind.data.prepare_invoices --fatura data/raw/FATURA, then python -m documind.training.train_invoices",
    "receipt": "python -m documind.training.train_receipts",
    "cheque": "python -m documind.training.train_cheques",
    "contract": "python -m documind.training.train_contracts",
}


class InvoiceDocumentExtractor(BaseDocumentExtractor):
    """Concrete extractor delegating invoice extraction to a lazy ``FieldExtractor``."""

    doc_type = "invoice"
    csv_filename = CSV_NAMES["invoice"]

    def __init__(self, extractor_getter: Callable[[], Any]) -> None:
        self._get_extractor = extractor_getter

    def is_available(self) -> bool:
        from . import invoice_yolo

        return invoice_yolo.model_available()

    def get_columns(self) -> list[str]:
        return list(self._get_extractor().columns)

    def extract_bytes(self, data: bytes, filename: str = "document") -> dict[str, Any]:
        ex = self._get_extractor()
        result = ex.extract_bytes(data, filename)
        result["columns"] = ex.columns
        return result


class ReceiptDocumentExtractor(BaseDocumentExtractor):
    """Concrete extractor for thermal receipts."""

    doc_type = "receipt"
    csv_filename = CSV_NAMES["receipt"]

    def is_available(self) -> bool:
        from . import receipts

        return receipts.model_available()

    def get_columns(self) -> list[str]:
        from .receipts import RECEIPT_COLUMNS

        return list(RECEIPT_COLUMNS)

    def extract_bytes(self, data: bytes, filename: str = "document") -> dict[str, Any]:
        from . import receipts

        return receipts.extract_receipt_bytes(data, filename)


class ChequeDocumentExtractor(BaseDocumentExtractor):
    """Concrete extractor for bank cheques."""

    doc_type = "cheque"
    csv_filename = CSV_NAMES["cheque"]

    def is_available(self) -> bool:
        from . import cheques

        return cheques.model_available()

    def get_columns(self) -> list[str]:
        from .cheques import CHEQUE_COLUMNS

        return list(CHEQUE_COLUMNS)

    def extract_bytes(self, data: bytes, filename: str = "document") -> dict[str, Any]:
        from . import cheques

        return cheques.extract_cheque_bytes(data, filename)


class ContractDocumentExtractor(BaseDocumentExtractor):
    """Concrete extractor for loan contracts."""

    doc_type = "contract"
    csv_filename = CSV_NAMES["contract"]

    def is_available(self) -> bool:
        from . import contracts

        return contracts.model_available()

    def get_columns(self) -> list[str]:
        from .contracts import CONTRACT_COLUMNS

        return list(CONTRACT_COLUMNS)

    def extract_bytes(self, data: bytes, filename: str = "document") -> dict[str, Any]:
        from . import contracts

        return contracts.extract_contract_bytes(data, filename)


def _default_router(
    data: bytes, filename: str = "document", available: tuple[str, ...] | list[str] = router.TYPES
) -> dict[str, Any]:
    return router.detect_type(data, filename, available)


class DocumentService:
    """Orchestrates document routing, polymorphic extraction, and per-type CSV bundling."""

    def __init__(
        self,
        extractors: Mapping[str, DocumentExtractor] | None = None,
        router_fn: DocumentTypeRouter | None = None,
    ) -> None:
        self._invoice: FieldExtractor | None = None
        self._router_fn: DocumentTypeRouter = router_fn or _default_router
        if extractors is None:
            default_list: list[DocumentExtractor] = [
                InvoiceDocumentExtractor(lambda: self.invoice()),
                ReceiptDocumentExtractor(),
                ChequeDocumentExtractor(),
                ContractDocumentExtractor(),
            ]
            self._extractors: dict[str, DocumentExtractor] = {ext.doc_type: ext for ext in default_list}
        else:
            self._extractors = dict(extractors)

    def available(self) -> dict[str, bool]:
        """Return availability status for every registered document type."""
        return {doc_type: ext.is_available() for doc_type, ext in self._extractors.items()}

    @property
    def invoice_loaded(self) -> bool:
        return self._invoice is not None

    def invoice(self) -> FieldExtractor:
        if self._invoice is None:
            self._invoice = FieldExtractor()
        return self._invoice

    def columns(self, doc_type: str) -> list[str]:
        ext = self._extractors.get(doc_type)
        if ext is not None:
            return list(ext.get_columns())
        return list(self.invoice().columns)

    def _csv_name(self, doc_type: str) -> str:
        ext = self._extractors.get(doc_type)
        if ext is not None and getattr(ext, "csv_filename", None):
            return ext.csv_filename
        return CSV_NAMES.get(doc_type, f"{doc_type}.csv")

    def extract(self, data: bytes, filename: str = "document", doc_type: str = "auto") -> dict[str, Any]:
        av = self.available()
        routing = None
        if doc_type == "auto":
            if not any(av.values()):
                raise ModelNotFound(
                    "No model is installed. Train one: " + "  /  ".join(f"{t}: {c}" for t, c in TRAIN_CMD.items())
                )
            available_types = [t for t, ok in av.items() if ok]
            routing = self._router_fn(data, filename, available_types)
            doc_type = routing["doc_type"]
        if doc_type not in self._extractors:
            known = ", ".join(self._extractors)
            raise ValueError(f"Unknown document type '{doc_type}' (use auto, {known}).")
        if not av.get(doc_type, False):
            cmd = TRAIN_CMD.get(doc_type, "train or install the model")
            raise ModelNotFound(f"The {doc_type} model is not installed. Train it first:  {cmd}")
        try:
            result = self._extractors[doc_type].extract_bytes(data, filename)
        except SystemExit as exc:
            raise ModelNotFound(str(exc)) from exc
        result["doc_type"] = doc_type
        result["doc_type_source"] = "auto" if routing else "manual"
        if routing:
            result["routing"] = routing
        return result

    def to_csv(self, doc_type: str, results: list[dict[str, Any]]) -> bytes:
        cols = results[0].get("columns") if results else None
        return rows_to_csv([r["row"] for r in results], cols or self.columns(doc_type))

    def csv_files(self, results: list[dict[str, Any]]) -> dict[str, bytes]:
        """Group extraction results by ``doc_type`` and return ``{csv_filename: csv_bytes}``."""
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in results:
            groups.setdefault(r.get("doc_type", "invoice"), []).append(r)
        return {self._csv_name(t): self.to_csv(t, rs) for t, rs in groups.items()}


__all__ = [
    "CSV_NAMES",
    "ChequeDocumentExtractor",
    "ContractDocumentExtractor",
    "DocumentService",
    "InvoiceDocumentExtractor",
    "LABELS",
    "ReceiptDocumentExtractor",
    "TRAIN_CMD",
]
