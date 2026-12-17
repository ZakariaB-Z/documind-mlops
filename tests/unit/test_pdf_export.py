"""The PDF report of a reading (documind.inference.pdf_export) and the helper the page uses.   pytest -q tests/unit/test_pdf_export.py"""

import pytest

mu = pytest.importorskip("pymupdf", reason="PyMuPDF is not installed")

from documind.inference import calc_verify
from documind.inference.pdf_export import result_to_pdf, results_to_pdf


def text_of(pdf: bytes) -> str:
    doc = mu.open("pdf", pdf)
    return "\n".join(p.get_text() for p in doc)


def invoice(**kw):
    r = {
        "doc_type": "invoice",
        "n_pages": 1,
        "fields": [
            {"label": "NUMBER", "text": "INV-2041", "confidence": 0.93},
            {"label": "TOTAL", "text": "1 240,50 MAD", "confidence": 0.88},
        ],
        "items": [
            {"description": "Web hosting", "qty": "1", "unit_price": "120.00", "amount": "120.00"},
            {"description": "Domain", "qty": "2", "unit_price": "15.00", "amount": "30.00"},
        ],
        "items_check": {
            "columns": [
                {"key": "description", "label": "Description"},
                {"key": "qty", "label": "qty"},
                {"key": "unit_price", "label": "unit_price"},
                {"key": "amount", "label": "amount"},
            ]
        },
        "checks": {"rows_arithmetic": True, "dates_valid": None, "iban_valid": None},
        "warnings": [{"message": "Not found: DATE."}],
    }
    r.update(kw)
    return r


def test_one_valid_pdf_with_a_section_per_document():
    pdf = results_to_pdf([invoice(), invoice(doc_type="receipt", warnings=[])], ["a.png", "b.jpg"])
    assert pdf[:5] == b"%PDF-"
    doc = mu.open("pdf", pdf)
    assert len(doc) == 2  # each document starts on its own page
    t = text_of(pdf)
    assert "DocuMind extraction report" in t and "a.png" in t and "b.jpg" in t and "2 documents" in t


def test_fields_items_checks_and_warnings_are_in_the_report():
    t = text_of(result_to_pdf(invoice(), "inv.png"))
    for needle in (
        "NUMBER",
        "INV-2041",
        "93 %",
        "Web hosting",
        "Domain",
        "Not found: DATE.",
        "rows arithmetic",
        "passed",
    ):
        assert needle in t
    assert "Unit price" in t and "unit_price" not in t  # a column label that is only a key is made readable
    assert "2 other checks did not apply" in t  # the checks that did not apply are counted, not listed


def test_a_calculation_that_does_not_match_is_reported():
    bad = invoice(items=[{"description": "A", "qty": "3", "unit_price": "20.00", "amount": "50.00"}])
    assert "1 calculation does not match" in text_of(result_to_pdf(bad))


def test_nothing_is_flagged_when_only_the_total_was_read_and_tax_is_added_under_the_rows():
    r = invoice(
        fields=[{"label": "TOTAL", "text": "633.36", "confidence": 0.9}],
        items=[
            {"description": "a", "qty": "2", "unit_price": "123.00", "amount": "246.00"},
            {"description": "b", "qty": "1", "unit_price": "345.00", "amount": "345.00"},
        ],
    )
    rep = calc_verify.verify_calculations(r)
    assert rep["verdict"] == "ok" and rep["totals"][0]["status"] == "unchecked" and not rep["messages"]
    assert "do not match" not in text_of(result_to_pdf(r)) and "does not match" not in text_of(result_to_pdf(r))


def test_html_in_a_value_is_text_not_markup():
    r = invoice(fields=[{"label": "NOTE", "text": "<b>bold</b> & <script>x</script>", "confidence": 0.5}], warnings=[])
    assert "<b>bold</b> & <script>x</script>" in text_of(result_to_pdf(r))


def test_accents_and_arabic_are_drawn():
    r = invoice(
        fields=[
            {"label": "SELLER", "text": "Société Générale café", "confidence": 0.9},
            {"label": "NOTE", "text": "فاتورة", "confidence": 0.9},
        ],
        warnings=[],
    )
    t = text_of(result_to_pdf(r))
    assert "Société Générale café" in t and any("\u0600" <= c <= "\u06ff" or "\ufb50" <= c <= "\ufefc" for c in t)


def test_names_are_optional_and_no_result_still_gives_a_pdf():
    assert "document 1" in text_of(results_to_pdf([invoice()]))
    t = text_of(results_to_pdf([]))
    assert "0 documents" in t and "no document" in t


def test_a_long_table_continues_on_the_next_pages():
    r = invoice(
        items=[{"description": f"Item {i}", "qty": "1", "unit_price": "1.00", "amount": "1.00"} for i in range(1, 121)],
        warnings=[],
    )
    assert len(mu.open("pdf", results_to_pdf([r], ["long.png"]))) >= 2


def test_cheque_and_contract_results_without_items_work():
    cheque = {
        "doc_type": "cheque",
        "fields": [{"label": "AMOUNT", "text": "150.00", "confidence": 0.8}],
        "checks": {"amount_match": False},
        "warnings": [],
    }
    t = text_of(
        results_to_pdf(
            [cheque, {"doc_type": "contract", "fields": [], "warnings": [{"message": "x"}]}], ["c.png", "k.png"]
        )
    )
    assert "Cheque" in t and "150.00" in t and "amount match" in t and "failed" in t


def test_the_page_helper_gives_the_same_bytes_and_remembers_them():
    from documind.ui import helpers as H

    H._pdf_cached.cache_clear()
    a = H.pdf_report([invoice()], ["a.png"])
    b = H.pdf_report([invoice()], ["a.png"])
    assert a == b and H._pdf_cached.cache_info().hits == 1
    assert H.DOWNLOAD_FORMATS == ("CSV", "PDF")
