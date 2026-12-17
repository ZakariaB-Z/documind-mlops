"""Tiny text (a 376 x 531 px invoice, letters of 4 px): the small-text reader, the repairs from the arithmetic, the dates.   pytest -q tests/test_small_text.py"""

import numpy as np
import pytest

from documind.inference import fieldrules, invoice_checks, postprocess as P
from documind.inference.extractor import FieldExtractor
from documind.ocr import rapid

H = 8.0


def w(text, x0, y, width=None):
    width = width or 5.0 * len(text)
    return {
        "text": text,
        "x0": float(x0),
        "x1": float(x0 + width),
        "y0": float(y - H / 2),
        "y1": float(y + H / 2),
        "conf": 80.0,
    }


# ---------------------------------------------------------------- the reader
def test_words_are_cut_from_the_character_boxes_of_a_line():
    chars = list("Total 633.36")
    boxes = [[[10 + 4 * i, 5], [14 + 4 * i, 5], [14 + 4 * i, 13], [10 + 4 * i, 13]] for i in range(len(chars))]
    item = [[[10, 5], [58, 5], [58, 13], [10, 13]], "Total 633.36", 0.9, boxes, chars, [0.9] * len(chars)]
    ws = rapid._words_of_line(item, 1.0)
    assert (
        [x["text"] for x in ws] == ["Total", "633.36"]
        and ws[0]["x1"] <= ws[1]["x0"]
        and ws[1]["conf"] == pytest.approx(90.0)
    )
    ws2 = rapid._words_of_line(item, 2.0)  # a picture read at x2: the boxes come back in the original pixels
    assert ws2[0]["x0"] == pytest.approx(ws[0]["x0"] / 2)


def test_words_without_character_boxes_share_the_width_of_the_line():
    ws = rapid._words_of_line([[[0, 0], [100, 0], [100, 10], [0, 10]], "ab cdefgh", 0.8], 1.0)
    assert (
        [x["text"] for x in ws] == ["ab", "cdefgh"]
        and ws[0]["x1"] <= ws[1]["x0"]
        and ws[1]["x1"] == pytest.approx(100.0)
    )


def test_nothing_changes_when_the_reader_is_not_installed_or_switched_off(monkeypatch):
    monkeypatch.setattr(rapid, "_engine", lambda: None)
    assert rapid.run_rapid(np.zeros((20, 20, 3), np.uint8)) == [] and rapid.wanted(np.zeros((20, 20, 3), np.uint8)) == (
        False,
        False,
    )
    monkeypatch.setenv("OCR_SMALL_ENGINE", "off")
    assert not rapid.enabled()


def test_fuse_votes_and_adds_what_the_first_reading_missed():
    a = [w("123.99", 100, 50), w("Total", 10, 90)]
    b = [w("123.00", 100, 50), w("2", 10, 50, 5), w("Total", 10, 90)]
    c = [w("123.00", 101, 50), w("2", 10, 50, 5), w("Totai", 10, 90)]
    out = rapid.fuse([a, b, c])
    assert sorted(x["text"] for x in out) == [
        "123.00",
        "2",
        "Total",
    ]  # 123.00 (2 votes of 3), the quantity added (2 readings agree), Total (2 of 3)


def test_the_text_height_decides_who_reads(monkeypatch):
    monkeypatch.setattr(rapid, "_engine", lambda: object())
    monkeypatch.setattr(rapid, "text_height", lambda img: 4.0)
    assert rapid.wanted(np.zeros((9, 9), np.uint8)) == (True, True)
    monkeypatch.setattr(rapid, "text_height", lambda img: 8.0)
    assert rapid.wanted(np.zeros((9, 9), np.uint8)) == (False, True)
    monkeypatch.setattr(rapid, "text_height", lambda img: 20.0)
    assert rapid.wanted(np.zeros((9, 9), np.uint8)) == (False, False)


def test_a_field_takes_the_words_of_the_better_reading_inside_its_box():
    fields = [
        {"label": "DATE", "text": "123 Steet 123", "confidence": 0.6, "bbox": [10.0, 40.0, 120.0, 60.0], "page": 1},
        {"label": "TOTAL", "text": "x", "confidence": 0.6, "bbox": [300, 300, 340, 310], "page": 1},
    ]
    words = [w("03.", 12, 50), w("07.", 32, 50), w("2025", 52, 50), w("far", 200, 200)]
    out = FieldExtractor._reread_fields(fields, words)
    assert out[0]["text"] == "03. 07. 2025" and out[1]["text"] == "x"  # no word in the second box: it keeps what it had


# ---------------------------------------------------------------- a table without readable header: Qty | Description | Unit price | Amount
def page():
    return [
        w("2", 24, 190),
        w("Item", 70, 190),
        w("1", 95, 190),
        w("123.00", 240, 190),
        w("246.0", 320, 190),
        w("Item", 70, 202),
        w("2", 95, 202),
        w("34500", 238, 202),
        w("345.0", 320, 202),
    ]  # the quantity of row 2 was not read; its price lost the decimal point


def test_a_row_without_quantity_and_a_price_without_decimal_point_are_restored():
    items, _, _ = P.extract_line_items(page(), 376, 531)
    assert len(items) == 2
    assert [it["qty"] for it in items] == ["2", "1"] and [it["unit_price"] for it in items] == ["123.00", "345.00"]
    assert [it["description"] for it in items] == [
        "Item 1",
        "Item 2",
    ]  # the description sits between two number columns
    assert [round(float(it["amount"]), 2) for it in items] == [246.0, 345.0]


def test_plain_row_repairs():
    it = {"qty": "2", "unit_price": "123.00", "amount": "245.9"}
    assert P._repair_plain_row(1, it) and it["amount"] == "246.00"  # within 0.5 % of quantity x unit price
    far = {"qty": "2", "unit_price": "123.00", "amount": "260.00"}
    assert P._repair_plain_row(1, far) == [] and far["amount"] == "260.00"  # another number: not touched
    nq = {"qty": "", "unit_price": "345.00", "amount": "345.0"}
    assert P._repair_plain_row(2, nq) and nq["qty"] == "1"
    big = {"qty": "", "unit_price": "345.00", "amount": "690.00"}
    assert P._repair_plain_row(3, big) and big["qty"] == "2"


def test_cells_vote_across_readings_and_the_amount_follows():
    best = [{"qty": "2", "unit_price": "123.05", "amount": "246.10"}]
    others = [
        [{"qty": "2", "unit_price": "123.00", "amount": "246.00"}],
        [{"qty": "2", "unit_price": "123.00", "amount": "246.00"}],
        [{"qty": "2", "unit_price": "123.99", "amount": "245.9"}],
    ]
    votes = P._vote_cells(best, [best] + others)
    assert best[0]["unit_price"] == "123.00" and best[0]["amount"] == "246.00" and votes
    assert P._vote_cells([{"qty": "2"}], [[{"qty": "2"}]]) == []  # fewer than two other readings: no vote


def test_totals_are_not_computed_from_rows_whose_amounts_have_no_tax():
    items = [{"qty": "2", "unit_price": "123.00", "amount": "246.00", "description": "a"}]
    totals = {}
    P._totals_from_rows(items, totals, 1)
    assert "TOTAL" not in totals and "TAX" not in totals and totals["SUB_TOTAL"]["value"] == 246.0


# ---------------------------------------------------------------- dates
def test_a_date_written_with_spaces_is_a_date():
    assert (
        str(invoice_checks.parse_date("17. 07. 2025")) == "2025-07-17"
        and str(invoice_checks.parse_date("17.07.2025")) == "2025-07-17"
    )


def test_an_impossible_year_is_not_a_valid_date():
    res = invoice_checks.run_checks(
        [{"label": "DATE", "text": "03. 07. 2225"}, {"label": "TOTAL", "text": "10"}], [], {}
    )
    assert res["checks"]["dates_valid"] is False


def test_a_year_with_one_wrong_digit_is_restored_from_the_other_date():
    fields = [{"label": "DATE", "text": "03. 07. 2225"}, {"label": "DUE_DATE", "text": "17. 07. 2025"}]
    assert (
        fieldrules.repair_dates(fields) and fields[0]["text"] == "03. 07. 2025" and fields[1]["text"] == "17. 07. 2025"
    )
    two = [{"label": "DATE", "text": "03.07.2025"}, {"label": "DUE_DATE", "text": "17.07.2019"}]
    assert fieldrules.repair_dates(two) == [] and two[1]["text"] == "17.07.2019"  # both plausible: nothing is changed


def test_no_false_alarm_when_the_total_includes_taxes_printed_under_the_rows():
    res = invoice_checks.run_checks(
        [{"label": "TOTAL", "text": "633.36"}],
        [
            {"qty": "2", "unit_price": "123.00", "amount": "246.00"},
            {"qty": "1", "unit_price": "345.00", "amount": "345.00"},
        ],
        {"items_sum": 591.0},
    )
    assert res["checks"]["items_sum"] is None and not any("line items add up" in w["message"] for w in res["warnings"])
