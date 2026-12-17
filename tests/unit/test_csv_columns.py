"""The CSV of an invoice has no GST / GSTIN columns (the amounts are still read: the checks use them), and the page is centered."""

import csv
import io

from documind.inference.export import DROPPED_COLUMNS, csv_columns, keep_columns, rows_to_csv
from documind.ui import helpers as H
from documind.ui import theme as T

CLASSES = [
    "INVOICE_NUMBER",
    "SELLER",
    "GSTIN_SELLER",
    "BUYER",
    "GSTIN_BUYER",
    "GSTIN",
    "SUB_TOTAL",
    "GST",
    "TAX",
    "TOTAL",
]


def header(data: bytes) -> list[str]:
    return next(csv.reader(io.StringIO(data.decode("utf-8-sig"))))


def test_the_gst_columns_are_not_in_the_column_list():
    cols = csv_columns(CLASSES)
    assert cols == [
        "file",
        "INVOICE_NUMBER",
        "SELLER",
        "BUYER",
        "SUB_TOTAL",
        "TAX",
        "TOTAL",
        "N_ITEMS",
        "CHECKS",
        "ITEMS",
    ]
    assert DROPPED_COLUMNS == {"GST", "GSTIN", "GSTIN_BUYER", "GSTIN_SELLER"} and keep_columns(
        ["gst", "Gstin_Buyer", "total"]
    ) == ["total"]


def test_the_csv_never_contains_them_even_for_a_result_stored_with_them():
    row = {
        "file": "a.png",
        "TOTAL": "118,00",
        "GST": "18,00",
        "GSTIN_BUYER": "27AAAPL1234C1ZV",
        "GSTIN_SELLER": "29BBBPL1234C1ZV",
        "GSTIN": "x",
        "TAX": "18,00",
    }
    old_columns = ["file", "TOTAL", "GST", "GSTIN_BUYER", "GSTIN_SELLER", "GSTIN", "TAX"]
    data = rows_to_csv([row], old_columns)
    assert header(data) == ["file", "TOTAL", "TAX"] and b"27AAAPL" not in data and b"29BBBPL" not in data
    files = H.csv_by_type([{"doc_type": "invoice", "row": row, "columns": old_columns}])  # the UI download
    assert header(files["invoices.csv"]) == ["file", "TOTAL", "TAX"]


def test_other_columns_and_other_document_types_are_untouched():
    assert header(rows_to_csv([{"file": "r.png", "TOTAL": "5"}], ["file", "TOTAL", "TAX", "VENDOR"])) == [
        "file",
        "TOTAL",
        "TAX",
        "VENDOR",
    ]


def test_the_content_of_the_page_is_centered_not_pinned_to_the_left():
    css = T.CSS
    assert ".block-container{max-width:1136px;margin:0 auto!important" in css and "margin:0 auto 0 0" not in css
