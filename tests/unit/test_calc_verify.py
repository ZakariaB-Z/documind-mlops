"""verify_calculations: the calculations of an invoice / receipt recomputed from the items that were read.   pytest -q tests/test_calc_verify.py"""

from documind.inference.calc_verify import verify_calculations


def F(**kw):
    return [{"label": k, "text": v, "confidence": 0.9} for k, v in kw.items()]


def item(desc, qty, price, amount, **extra):
    return {"description": desc, "qty": qty, "unit_price": price, "amount": amount, **extra}


def test_everything_adds_up():
    r = {
        "fields": F(SUB_TOTAL="85.00", TAX="17.00", TOTAL="102.00"),
        "items": [item("Pen", "10", "2.50", "25.00"), item("Book", "3", "20.00", "60.00")],
    }
    v = verify_calculations(r)
    assert v["verdict"] == "ok" and not v["messages"]
    assert [x["status"] for x in v["rows"]] == ["ok", "ok"] and v["rows"][0]["expected"] == 25.0
    assert {t["key"]: t["status"] for t in v["totals"]} == {"items_sum": "ok", "total": "ok", "tax_rate": "ok"}


def test_a_wrong_row_says_which_cell_is_probably_misread():
    r = {
        "fields": F(SUB_TOTAL="85.00", TOTAL="85.00"),
        "items": [item("Pen", "10", "2.50", "25.00"), item("Book", "3", "20.00", "50.00")],
    }
    v = verify_calculations(r)
    bad = v["rows"][1]
    assert (
        v["verdict"] == "wrong" and bad["status"] == "wrong" and bad["expected"] == 60.0 and bad["difference"] == -10.0
    )
    assert "amount would be 60.00" in bad["hint"] and "unit price would be 16.67" not in bad["hint"]
    assert any("Row 2" in m for m in v["messages"])
    assert next(t for t in v["totals"] if t["key"] == "items_sum")["status"] == "wrong"  # 75 against 85


def test_the_unit_price_is_suggested_when_it_is_clean():
    v = verify_calculations({"fields": [], "items": [item("Cable", "4", "12.50", "40.00")]})
    assert "unit price would be 10.00" in v["rows"][0]["hint"] and v["rows"][0]["status"] == "wrong"


def test_total_does_not_match_subtotal_plus_tax():
    v = verify_calculations(
        {"fields": F(SUB_TOTAL="100.00", TAX="20.00", TOTAL="130.00"), "items": [item("A", "1", "100.00", "100.00")]}
    )
    t = next(t for t in v["totals"] if t["key"] == "total")
    assert t["status"] == "wrong" and t["computed"] == 120.0 and t["difference"] == -10.0 and v["verdict"] == "wrong"


def test_discount_in_percent_and_in_amount():
    pct = verify_calculations({"fields": F(SUB_TOTAL="200.00", DISCOUNT="10%", TOTAL="180.00"), "items": []})
    amt = verify_calculations({"fields": F(SUB_TOTAL="200.00", DISCOUNT="20.00", TOTAL="180.00"), "items": []})
    assert pct["totals"][0]["status"] == amt["totals"][0]["status"] == "ok"


def test_row_with_its_own_tax_is_fine():
    v = verify_calculations({"fields": [], "items": [item("A", "2", "50.00", "120.00", tax_amount="20.00")]})
    assert v["rows"][0]["status"] == "ok" and "tax" in v["rows"][0]["hint"]


def test_receipt_items_without_unit_price_are_only_summed():
    r = {
        "fields": F(SUBTOTAL="12,50", TOTAL="12,50"),
        "items": [
            {"description": "Lait", "qty": "2", "amount": "5,00"},
            {"description": "Pain", "qty": "1", "amount": "7,50"},
        ],
    }
    v = verify_calculations(r)
    assert (
        [x["status"] for x in v["rows"]] == ["unchecked", "unchecked"]
        and v["totals"][0]["status"] == "ok"
        and v["verdict"] == "ok"
    )


def test_a_row_without_amount_is_reported_in_the_sum():
    r = {"fields": F(SUB_TOTAL="30.00"), "items": [item("A", "1", "10.00", "10.00"), item("B", "1", "20.00", "")]}
    t = verify_calculations(r)["totals"][0]
    assert t["status"] == "wrong" and "1 row without an amount" in t["hint"]


def test_computed_values_are_not_used_as_proof():
    r = {
        "fields": [{"label": "SUB_TOTAL", "text": "10.00", "source": "computed"}, {"label": "TOTAL", "text": "10.00"}],
        "items": [item("A", "1", "10.00", "10.00")],
    }
    assert [t["key"] for t in verify_calculations(r)["totals"]] == ["items_sum"]


def test_nothing_to_check():
    v = verify_calculations({"fields": F(IBAN="x"), "items": []})
    assert v["verdict"] == "unchecked" and v["rows"] == [] and v["totals"] == []
    assert verify_calculations({})["verdict"] == "unchecked"
