"""Verify the calculations of an invoice or a receipt from the items that were read.

    verify_calculations(result) -> {"rows": [...], "totals": [...], "summary": {...}, "verdict": "ok" | "wrong" | "unchecked", "messages": [...]}

It recomputes everything and shows the difference, so the person sees WHERE a number is wrong (invoice_checks only says that something is):

    rows     one per item:  quantity x unit price = expected amount, compared with the amount that was read.
             status "ok" | "wrong" | "unchecked" (an item without quantity or unit price, e.g. on a receipt, cannot be recomputed).
             A wrong row says which cell is probably misread ("if the amount is right, the unit price would be 12.50").
    totals   the sum of the items against the printed subtotal (or total), subtotal + tax - discount against the printed total, and the tax rate that results.

Nothing is changed: it only reads `result["items"]` and `result["fields"]` (a value computed by DocuMind itself is not used as proof, it would be circular).
It works on invoices (SUB_TOTAL, TAX, GST, DISCOUNT, TOTAL) and receipts (SUBTOTAL, TAX, TOTAL); the result of a cheque or a contract has no items and gives "unchecked".
"""

from __future__ import annotations

import re

from ..features.patterns import parse_amount

MAX_DESC = 60


def _num(x) -> float | None:
    from .postprocess import _val

    return _val(str(x)) if x not in (None, "") else None


def _fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:,.2f}"


def _pct(text: str) -> float | None:
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*%", text or "")
    return float(m[1].replace(",", ".")) if m else None


def _tol(x: float) -> float:
    return max(0.02, 0.0015 * abs(x))


def _hint(a: float, q: float, p: float) -> str:
    """Which of the three cells is probably misread, when quantity x unit price does not give the amount."""
    parts = [f"if the quantity and the unit price are right, the amount would be {_fmt(q * p)}"]
    if q and abs(round(a / q, 2) * q - a) <= 0.005:
        parts.append(f"if the amount is right, the unit price would be {_fmt(a / q)}")
    if p:
        k = a / p
        if abs(k * 2 - round(k * 2)) < 0.02:  # a whole or half quantity: 3, 2.5
            parts.append(
                f"or the quantity {k:g}" if len(parts) > 1 else f"if the amount is right, the quantity would be {k:g}"
            )
    return "; ".join(parts)


def _row(n: int, it: dict) -> tuple[dict, float | None]:
    from .postprocess import _row_consistent

    a, q, p = _num(it.get("amount")), _num(it.get("qty")), _num(it.get("unit_price"))
    row = {
        "n": n,
        "description": str(it.get("description", "") or "")[:MAX_DESC],
        "qty": str(it.get("qty", "") or ""),
        "unit_price": str(it.get("unit_price", "") or ""),
        "amount": str(it.get("amount", "") or ""),
        "expected": None,
        "difference": None,
        "status": "unchecked",
        "hint": "",
        "message": "",
    }
    if a is None:
        row["hint"] = "no amount was read"
        return row, None
    if q is None or p is None:
        row["hint"] = "needs a quantity and a unit price to be recomputed"
        return row, a
    expected = round(q * p, 2)
    row["expected"], row["difference"] = expected, round(a - expected, 2)
    if _row_consistent(it, a, q, p):
        row["status"] = "ok"
        if abs(row["difference"]) > 0.011:
            row["hint"] = "the gap matches the tax of the row"
    else:
        row["status"] = "wrong"
        row["hint"] = _hint(a, q, p)
        row["message"] = (
            f"Row {n} ({row['description'][:40] or 'no description'}): {q:g} x {_fmt(p)} = {_fmt(expected)}, but the amount read is {_fmt(a)} - {row['hint']}."
        )
    return row, a


def _total(
    key: str,
    label: str,
    formula: str,
    computed: float | None,
    printed: float | None,
    printed_label: str,
    ok: bool | None,
    hint: str = "",
    unit: str = "",
) -> dict:
    return {
        "key": key,
        "label": label,
        "formula": formula,
        "computed": computed,
        "printed": printed,
        "printed_label": printed_label,
        "unit": unit,
        "difference": None if computed is None or printed is None else round(computed - printed, 2),
        "status": "unchecked" if ok is None else "ok" if ok else "wrong",
        "hint": hint,
    }


def verify_calculations(result: dict) -> dict:
    fields = result.get("fields") or []
    items = result.get("items") or []
    F: dict[str, str] = {}
    for f in fields:
        if f.get("source") != "computed":
            F.setdefault(str(f.get("label", "")).upper().replace(" ", "_"), str(f.get("text", "")))
    amount = lambda *keys: next((parse_amount(F[k]) for k in keys if k in F and parse_amount(F[k]) is not None), None)
    sub, tax, gst, tot = amount("SUB_TOTAL", "SUBTOTAL"), amount("TAX"), amount("GST"), amount("TOTAL", "AMOUNT_DUE")
    disc, disc_pct = amount("DISCOUNT"), _pct(F.get("DISCOUNT", ""))

    rows, amounts = [], []
    for i, it in enumerate(items, 1):
        r, a = _row(i, it)
        rows.append(r)
        if a is not None:
            amounts.append(a)

    totals: list[dict] = []
    # 1. the items add up
    if amounts:
        isum = round(sum(amounts), 2)
        missing = len(rows) - len(amounts)
        cands = [
            (l, v)
            for l, v in (
                ("subtotal", sub),
                ("total", tot),
                ("subtotal + tax", sub + tax if sub is not None and tax is not None else None),
            )
            if v is not None
        ]
        if cands:
            hit = next(((l, v) for l, v in cands if abs(isum - v) <= _tol(v)), None)
            lab, val = hit or cands[0]
            hint = (
                ""
                if hit
                else "a row may be missing or misread"
                + (f" ({missing} row{'s' if missing != 1 else ''} without an amount)" if missing else "")
            )
            verdict: bool | None = bool(hit)
            if (
                not hit and sub is None and tot is not None and isum <= tot + _tol(tot) and not missing
            ):  # no subtotal was read: the tax / shipping under the rows make the total bigger
                verdict, hint = (
                    None,
                    "no subtotal was read: the tax or shipping printed under the rows makes the total bigger than the rows",
                )
            totals.append(
                _total(
                    "items_sum",
                    "Sum of the items",
                    " + ".join(_fmt(a) for a in amounts[:6]) + (" + ..." if len(amounts) > 6 else ""),
                    isum,
                    val,
                    f"printed {lab}",
                    verdict,
                    hint,
                )
            )
    # 2. subtotal + tax - discount = total
    if sub is not None and tot is not None:
        taxes = (tax or 0.0) + (gst if gst is not None and tax is None else 0.0)
        variants = {sub + taxes, sub + taxes - (disc or 0.0)}
        if disc_pct is not None:
            variants.add(sub * (1 - disc_pct / 100.0) + taxes)
        expected = sub + taxes - (disc or 0.0)
        formula = (
            f"{_fmt(sub)}" + (f" + {_fmt(taxes)} tax" if taxes else "") + (f" - {_fmt(disc)} discount" if disc else "")
        )
        if abs(tot - sub) <= _tol(tot) or any(abs(tot - v) <= _tol(tot) for v in variants):
            totals.append(_total("total", "Subtotal + tax - discount", formula, expected, tot, "printed total", True))
        elif tax is not None or gst is not None or disc is not None:
            totals.append(
                _total(
                    "total",
                    "Subtotal + tax - discount",
                    formula,
                    expected,
                    tot,
                    "printed total",
                    False,
                    "the subtotal, the tax, the discount or the total is misread",
                )
            )
        else:
            totals.append(
                _total(
                    "total",
                    "Subtotal + tax - discount",
                    formula,
                    None,
                    tot,
                    "printed total",
                    None,
                    "no tax or discount was read, so the gap cannot be explained",
                )
            )
    # 3. the tax rate that results
    if sub and tax is not None and sub > 0:
        rate = round(100.0 * tax / sub, 2)
        plausible = 0.0 <= rate <= 30.0
        totals.append(
            _total(
                "tax_rate",
                "Tax rate that results",
                f"{_fmt(tax)} / {_fmt(sub)}",
                rate,
                None,
                "",
                plausible,
                "" if plausible else "not a plausible tax rate: the tax or the subtotal is misread",
                unit="%",
            )
        )

    count = lambda seq, s: sum(1 for x in seq if x["status"] == s)
    summary = {
        "rows_ok": count(rows, "ok"),
        "rows_wrong": count(rows, "wrong"),
        "rows_unchecked": count(rows, "unchecked"),
        "totals_ok": count(totals, "ok"),
        "totals_wrong": count(totals, "wrong"),
        "totals_unchecked": count(totals, "unchecked"),
    }
    wrong = summary["rows_wrong"] + summary["totals_wrong"]
    verdict = "wrong" if wrong else "ok" if summary["rows_ok"] + summary["totals_ok"] else "unchecked"
    messages = [r["message"] for r in rows if r["status"] == "wrong"]
    for t in totals:
        if t["status"] == "wrong":
            messages.append(
                f"{t['label']}: {t['formula']} = {_fmt(t['computed'])}{t['unit']}, {t['printed_label']} {_fmt(t['printed'])}"
                + (f" - {t['hint']}." if t["hint"] else ".")
            )
    return {"rows": rows, "totals": totals, "summary": summary, "verdict": verdict, "messages": messages}
