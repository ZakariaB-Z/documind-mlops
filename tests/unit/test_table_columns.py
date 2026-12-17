"""Line items read column by column.   pytest -q tests/test_table_columns.py

The words are placed by hand (no OCR): the layouts that make a row-by-row reader lose or mix up items."""

from documind.inference import postprocess as P
from documind.inference.invoice_checks import run_checks

H = 10.0
COLS = [
    (20, 40),
    (70, 230),
    (260, 302),
    (330, 384),
    (410, 456),
    (485, 540),
    (570, 602),
    (630, 686),
    (715, 747),
    (775, 830),
    (860, 916),
]  # x ranges of the 11 columns of a GST invoice
WIDTH = 960


def w(text, x0, y, width=None):
    width = width or 6.0 * len(text)
    return {
        "text": text,
        "x0": float(x0),
        "x1": float(x0 + width),
        "y0": float(y - H / 2),
        "y1": float(y + H / 2),
        "conf": 90.0,
    }


def right(text, col, y):  # numbers are right-aligned in their column
    x1 = COLS[col][1] - 3
    return w(text, x1 - 6.0 * len(text), y)


def ctr(text, col, y):  # header cells are centred over their column
    cx = (COLS[col][0] + COLS[col][1]) / 2
    return w(text, cx - 3.0 * len(text), y)


def header():
    return [
        ctr("Unit", 4, 100),
        ctr("Taxable", 5, 100),
        ctr("CGST", 6, 100),
        ctr("CGST", 7, 100),
        ctr("SGST", 8, 100),
        ctr("SGST", 9, 100),
        ctr("Sr.", 0, 112),
        w("Description", 120, 112),
        w("of", 192, 112),
        ctr("HSN/SAC", 2, 112),
        ctr("Quantity", 3, 112),
        ctr("Price", 4, 112),
        ctr("Value", 5, 112),
        ctr("Amount", 7, 112),
        ctr("Amount", 9, 112),
        ctr("Total", 10, 112),
        ctr("No.", 0, 124),
        w("Goods/Services", 106, 124),
        ctr("Code", 2, 124),
        ctr("(3)", 4, 124),
        ctr("(%)", 6, 124),
        ctr("(@)", 7, 124),
        ctr("(%)", 8, 124),
        ctr("(@)", 9, 124),
        ctr("(®)", 10, 124),
    ]


def row(y, values, desc_lines=()):
    """values = id, hsn, qty, price, taxable, cgst %, cgst amt, sgst %, sgst amt, total.  desc_lines = [(text, y)]."""
    cols = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    out = [right(v, c, y) if c != 0 else ctr(v, 0, y) for v, c in zip(values, cols) if v]
    for text, yy in desc_lines:
        x = 74
        for word in text.split():
            out.append(w(word, x, yy))
            x += 6 * len(word) + 5
    return out


def page():
    words = header()
    words += row(160, ["1", "1234", "10", "500", "5000", "9%", "450", "9%", "450", "5900"], [("Product A", 160)])
    words += row(
        215,
        ["2", "5678", "5", "1000", "5000", "9%", "450", "9%", "450", "5900"],
        [("Product B premium", 203), ("edition with warranty", 227)],
    )  # two lines, centred round the numbers
    words += row(270, ["3", "9021", "20", "25", "500", "9%", "45", "9%", "45", "590"], [("Cable set", 270)])
    return words


def test_gst_table_with_a_three_line_header_and_centred_wrapped_descriptions():
    items, last, meta = P.extract_line_items(page(), WIDTH, 400)
    assert [it["qty"] for it in items] == ["10", "5", "20"]
    assert [it["unit_price"] for it in items] == ["500", "1000", "25"]
    assert [it["amount"] for it in items] == ["5900", "5900", "590"]
    assert [it["description"] for it in items] == [
        "Product A",
        "Product B premium edition with warranty",
        "Cable set",
    ]  # each description stays with ITS row
    assert items[1]["cgst_amount"] == "450" and items[1]["sgst_pct"] == "9%" and items[1]["taxable_value"] == "5000"


def test_the_column_reader_alone_keeps_every_cell_in_its_column():
    items, _, meta = P._extract_by_columns(page(), WIDTH, 400)
    assert len(items) == 3 and [c["key"] for c in meta["columns"]][:3] == ["id", "description", "hsn_sac_code"]
    assert all(it["id"] == str(i) for i, it in enumerate(items, 1))


def test_the_unit_price_column_is_found_by_arithmetic_when_its_header_is_unreadable():
    words = [x for x in header() if x["text"] not in ("Price", "Unit", "(3)")] + [
        ctr("praprea", 4, 112)
    ]  # "Unit Price (Rs)" read as "praprea" by the OCR
    words += row(160, ["1", "1234", "10", "500", "5000", "9%", "450", "9%", "450", "5900"], [("Product A", 160)])
    words += row(200, ["2", "5678", "5", "1000", "5000", "9%", "450", "9%", "450", "5900"], [("Product B", 200)])
    items, _, _ = P._extract_by_columns(words, WIDTH, 400)
    assert [it["unit_price"] for it in items] == ["500", "1000"] and [it["taxable_value"] for it in items] == [
        "5000",
        "5000",
    ]


def test_cuts_follow_the_data_not_the_centre_of_the_header():
    cols = [
        {"x0": 55, "x1": 76, "cat": "id"},
        {"x0": 208, "x1": 303, "cat": "desc"},
        {"x0": 446, "x1": 475, "cat": "qty"},
    ]  # header cells are centred over their column
    body = [
        w("1", 62, 170),
        w("Web", 98, 170),
        w("hosting", 135, 170),
        w("1", 485, 170, 6),
        w("2", 61, 200),
        w("Domain", 98, 200),
        w("name", 161, 200),
        w("2", 484, 200, 6),
    ]
    cuts = P._column_cuts(cols, body)
    assert (
        69 < cuts[0] < 98 and 201 < cuts[1] < 484
    )  # the description (left-aligned, under a centred header) is NOT cut in the middle


def test_a_row_of_goods_is_not_mistaken_for_the_total_row():
    words = header() + row(
        160, ["1", "1234", "10", "500", "5000", "9%", "450", "9%", "450", "5900"], [("Product A", 160)]
    )
    words += [w("=", 24, 205), w("TOTAL4", 74, 205)] + row(
        205, ["", "5678", "5", "1000", "5000", "9%", "450", "9%", "450", "5900"]
    )
    items, _, _ = P._extract_by_columns(words, WIDTH, 400)
    assert len(items) == 2 and items[1]["qty"] == "5"


def test_header_marks_read_as_numbers_do_not_end_the_header():
    lines = P._lines(header())
    hi = P._find_header(lines)
    a, z = P._header_block(lines, hi, WIDTH)
    assert z - a >= 2  # all three header lines are in the block ("(3)", "(@)", "(®)" are unit marks)


def test_cgst_plus_sgst_is_a_valid_row_tax():
    it = {"cgst_amount": "450", "sgst_amount": "450", "cgst_pct": "9%", "sgst_pct": "9%"}
    assert P._row_consistent(it, 5900.0, 10.0, 500.0)  # 5000 + 450 + 450
    assert not P._row_consistent(it, 5700.0, 10.0, 500.0)


def test_tax_rate_check_accepts_the_sum_of_cgst_and_sgst():
    items = [
        {
            "description": "A",
            "qty": "10",
            "unit_price": "500",
            "amount": "5900",
            "cgst_pct": "9%",
            "sgst_pct": "9%",
            "cgst_amount": "450",
            "sgst_amount": "450",
        }
    ]
    fields = [
        {"label": "SUB_TOTAL", "text": "5000.00"},
        {"label": "TAX", "text": "900.00"},
        {"label": "TOTAL", "text": "5900.00"},
    ]
    res = run_checks(fields, items)
    assert res["checks"]["tax_rate_consistent"] is True and res["checks"]["rows_arithmetic"] is True


# ---------------------------------------------------------------- small / blurred pages: the header cannot be read
def body_only():
    words = row(160, ["1", "1234", "10", "500", "5000", "9%", "450", "9%", "450", "5900"], [("Product A", 160)])
    words += row(
        215,
        ["2", "5678", "5", "1000", "5000", "9%", "450", "9%", "450", "5900"],
        [("Product B premium", 203), ("edition with warranty", 227)],
    )
    words += row(270, ["3", "9021", "20", "25", "500", "9%", "45", "9%", "45", "590"], [("Cable set", 270)])
    return words


def test_a_table_without_any_readable_header_is_found_from_its_numbers():
    junk = [w("Invoice", 40, 60), w("No:", 100, 60), w("INV-2041", 140, 60)]
    items, _, meta = P._extract_by_columns(junk + body_only(), WIDTH, 400)
    assert [it["qty"] for it in items] == ["10", "5", "20"] and [it["unit_price"] for it in items] == [
        "500",
        "1000",
        "25",
    ]
    assert [it["amount"] for it in items] == ["5900", "5900", "590"] and [it["taxable_value"] for it in items] == [
        "5000",
        "5000",
        "500",
    ]
    assert items[1]["description"] == "Product B premium edition with warranty"


def test_a_page_of_numbers_that_are_not_a_table_gives_nothing():
    words = [
        w(t, x, 100 + 20 * r) for r in range(4) for x, t in zip((40, 140, 240, 340), ("07", "112", "9", "3041"))
    ]  # no quantity x price relation anywhere
    assert P._extract_by_columns(words, WIDTH, 400)[0] == []


def test_the_columns_are_named_from_the_numbers_when_the_header_is_garbled():
    words = [
        ctr("Sr.", 0, 112),
        w("Description", 120, 112),
        ctr("Total", 10, 112),
        ctr("sest", 3, 112),
        ctr("Poin", 6, 112),
        ctr("oe", 8, 112),
    ] + body_only()
    items, _, _ = P._extract_by_columns(words, WIDTH, 400)
    assert (
        [it["qty"] for it in items] == ["10", "5", "20"]
        and [it["unit_price"] for it in items] == ["500", "1000", "25"]
        and items[0]["amount"] == "5900"
    )


def test_digits_the_ocr_read_as_letters_are_repaired_inside_a_column_of_numbers():
    words = header() + row(
        160, ["1", "1234", "10", "S00", "5000", "9%", "450", "9%", "450", "5900"], [("Product A", 160)]
    )
    words += row(215, ["2", "5678", "5", "1000", "5000", "9%", "450", "9%", "450", "5900"], [("Product B", 215)])
    items, _, _ = P._extract_by_columns(words, WIDTH, 400)
    assert items[0]["unit_price"] == "500" and items[1]["unit_price"] == "1000"


def test_repair_number():
    assert (
        P._repair_number("S00") == "500"
        and P._repair_number("2s") == "25"
        and P._repair_number("BS0") == "850"
        and P._repair_number("O.5") == "0.5"
    )
    assert (
        P._repair_number("Sl") is None and P._repair_number("cable") is None and P._repair_number("1234") is None
    )  # no digit to anchor on / not a number


# ---------------------------------------------------------------- the totals printed inside the table, and rows restored by their own arithmetic
def total_row(y, label="Total"):
    return [w(label, 74, y), right("10000", 5, y), right("900", 7, y), right("900", 9, y), right("11800", 10, y)]


def two_rows_and_a_total(label="Total"):
    words = header()
    words += row(160, ["1", "1234", "10", "500", "5000", "9%", "450", "9%", "450", "5900"], [("Product A", 160)])
    words += row(200, ["2", "5678", "5", "1000", "5000", "9%", "450", "9%", "450", "5900"], [("Product B", 200)])
    return words + total_row(240, label)


def test_tax_columns_are_named_from_the_numbers_so_that_the_row_check_can_see_them():
    items, _, meta = P._extract_by_columns(body_only(), WIDTH, 400)
    assert (
        items[0]["tax_amount"] == "450" and items[0]["tax_amount_2"] == "450"
    )  # 5000 x 9 % = 450: a tax amount, whatever the header says
    a, q, p = P._val(items[0]["amount"]), P._val(items[0]["qty"]), P._val(items[0]["unit_price"])
    assert P._row_consistent(items[0], a, q, p)  # 10 x 500 + 450 + 450 = 5900


def test_a_total_row_with_a_misread_label_is_the_footer_not_an_item():
    items, _, meta = P._extract_by_columns(two_rows_and_a_total("fotal"), WIDTH, 400)
    assert (
        len(items) == 2 and meta["footer"].get("amount") == "11800" and meta["footer"].get("taxable_value") == "10000"
    )
    items, _, meta = P._extract_by_columns(two_rows_and_a_total("Total"), WIDTH, 400)
    assert len(items) == 2 and meta["footer"].get("amount") == "11800"


def test_repair_rows_restores_what_the_row_says_and_nothing_else():
    base = {
        "description": "x",
        "qty": "5",
        "unit_price": "1000",
        "taxable_value": "5000",
        "tax_pct": "9%",
        "tax_amount": "450",
        "tax_pct_2": "9%",
        "tax_amount_2": "450",
    }
    rows = [
        {**base, "amount": "$900"},
        {**base, "amount": "5904"},
        {**base, "amount": ""},
        {**base, "amount": "5900"},
        {**base, "amount": "6100"},
    ]
    out = P._repair_rows(rows)
    assert [r["amount"] for r in rows] == [
        "5900",
        "5900",
        "5900",
        "5900",
        "6100",
    ]  # one character wrong -> restored, not read -> filled, right or really different -> left alone
    assert len(out) == 3 and "not read" in out[2]


def test_a_percentage_under_a_header_that_lost_its_percent_sign_is_not_a_tax_amount():
    it = {
        "qty": "10",
        "unit_price": "500",
        "cgst": "9%",
        "cgst_amount": "450",
        "sgst_pct": "9%",
        "sgst_amount": "450",
        "amount": "5909",
    }
    P._repair_rows([it])
    assert it["amount"] == "5900"  # 5000 + 450 + 450, not 5000 + 9 + 450 + 450


def test_the_total_row_of_the_table_wins_over_detector_fields_that_do_not_add_up():
    fields = [
        {"label": "SUB_TOTAL", "text": "10,000.00", "confidence": 0.8, "bbox": [0, 0, 1, 1], "page": 1},
        {
            "label": "TAX",
            "text": "900.00",
            "confidence": 0.8,
            "bbox": [0, 0, 1, 1],
            "page": 1,
        },  # a box on ONE of the two tax columns
        {"label": "TOTAL", "text": "11,800.00", "confidence": 0.8, "bbox": [0, 0, 1, 1], "page": 1},
    ]
    post = P.apply_rules(two_rows_and_a_total(), [dict(f) for f in fields], WIDTH, 400)
    got = {f["label"]: f["text"] for f in post["fields"]}
    assert (
        P.parse_amount(got["TAX"]) == 1800.0
        and P.parse_amount(got["SUB_TOTAL"]) == 10000.0
        and P.parse_amount(got["TOTAL"]) == 11800.0
    )
    ok = [dict(f) for f in fields]
    ok[1]["text"] = "1,800.00"  # detector fields that add up are never touched
    assert {f["label"]: f["text"] for f in P.apply_rules(two_rows_and_a_total(), ok, WIDTH, 400)["fields"]}[
        "TAX"
    ] == "1,800.00"


# ---------------------------------------------------------------- rows that add up, totals that follow from them
def test_tax_amount_columns_are_named_from_the_numbers_so_the_row_check_can_use_them():
    items, _, _ = P._extract_by_columns(body_only(), WIDTH, 400)
    assert items[0]["tax_amount"] == "450" and items[0]["tax_amount_2"] == "450" and items[0]["taxable_value"] == "5000"
    assert P._row_consistent(items[0], 5900.0, 10.0, 500.0)  # 5000 + 450 + 450: the taxable value is not a tax


def test_an_amount_damaged_by_one_character_is_restored_from_the_arithmetic_of_its_row():
    words = [
        x if not (x["text"] == "5900" and x["y0"] > 200) else {**x, "text": "$900"} for x in body_only()
    ]  # "5900" read as "$900" on row 2
    items, _, _ = P._extract_by_columns(words, WIDTH, 400)
    assert items[1]["amount"] == "$900"  # the column reader reads what is there ...
    reps = P._repair_rows(items)  # ... the rules restore it from quantity x unit price + the taxes of the row
    assert items[1]["amount"] == "5900" and len(reps) == 1 and "row 2" in reps[0]
    assert items[0]["amount"] == "5900"  # a row that adds up is left alone


def test_near_text():
    assert P._near_text("$900", 5900.0) and P._near_text("590", 5900.0) and P._near_text("59000", 5900.0)
    assert (
        not P._near_text("5900.00", 5900.0) and not P._near_text("1234", 5900.0) and not P._near_text("", 5900.0)
    )  # the number itself is not damaged


def test_a_number_that_really_differs_is_not_repaired():
    it = {
        "qty": "10",
        "unit_price": "500",
        "amount": "6200",
        "tax_amount": "450",
        "tax_amount_2": "450",
    }  # 5900 expected, 6200 read: another number, not a slip
    assert P._repair_rows([it]) == [] and it["amount"] == "6200"


def _tot(v):
    return {"text": f"{v:.2f}", "value": float(v), "bbox": [0, 0, 0, 0], "page": 1}


def test_totals_come_from_the_rows_when_the_printed_total_is_impossible():
    items = [
        {
            "qty": "10",
            "unit_price": "500",
            "taxable_value": "5000",
            "tax_amount": "450",
            "tax_amount_2": "450",
            "amount": "5900",
        },
        {
            "qty": "5",
            "unit_price": "1000",
            "taxable_value": "5000",
            "tax_amount": "450",
            "tax_amount_2": "450",
            "amount": "5900",
        },
    ]
    totals = {"TOTAL": _tot(900)}  # the Total row was garbled: 900 is smaller than one row
    P._totals_from_rows(items, totals, 1)
    assert (totals["TOTAL"]["value"], totals["SUB_TOTAL"]["value"], totals["TAX"]["value"]) == (
        11800.0,
        10000.0,
        1800.0,
    ) and totals["TAX"]["computed"]
    ok = {"TOTAL": _tot(12500)}  # a plausible total (shipping, rounding ...) is never replaced
    P._totals_from_rows(items, ok, 1)
    assert ok["TOTAL"]["value"] == 12500.0 and "computed" not in ok["TOTAL"]
    bad = [dict(items[0], amount="6200"), items[1]]  # a row that does not add up: nothing is computed from it
    t2 = {"TOTAL": _tot(900)}
    P._totals_from_rows(bad, t2, 1)
    assert t2["TOTAL"]["value"] == 900.0
