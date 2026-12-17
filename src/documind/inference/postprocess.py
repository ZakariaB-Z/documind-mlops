"""Rule-based layer that complements the LightGBM model.

The model is trained on FATURA's 50 templates and ignores the line-item table (TABLE is background in training).
This module reads, from the OCR words only (no training needed, works on any layout):

* the LINE ITEMS table: header row (Qty / Description / Unit price / Amount ...), then one row per item,
  columns found from the header positions; amounts are cross-checked with  qty x unit price  and with the Subtotal;
* the AMOUNTS by their label (Subtotal, Tax / VAT / GST, Discount, Total, Amount due) and a few key: value pairs
  (invoice number, PO number, dates).

`apply_rules` only fills what the model missed (an amount field without an amount, an empty field): a value the
model already found is kept.
"""

from __future__ import annotations

import copy
import difflib
import itertools
import logging
import re
from difflib import SequenceMatcher
from statistics import median

from ..features.patterns import DATE_RE, parse_amount
from .dates import find_dates

_NUM = re.compile(r"^[-(]?[$€£]?\d[\d,. ]*\)?[$€£]?$")
_HDR = {
    "desc": re.compile(
        r"^(descriptions?|items?|details?|products?|particulars?|services?|d[eé]signation|libell[eé]|article|produits?|prestations?)$"
    ),
    "qty": re.compile(r"^(qty|quantity|qte|qt[eé]|quantit[eé]|nb|hrs|hours|units|pcs)$"),
    "price": re.compile(r"^(price|rate|unit|cost|prix|pu|p\.?u\.?|tarif)$"),
    "amount": re.compile(r"^(amount|total|montant|ext|ht|ttc)$"),
    "tax": re.compile(r"^(tax|vat|gst|tva|taxe)$"),
    "id": re.compile(r"^(id|#|no|n°|nº|ref|sku|code|pos|nr)$"),
}
_STOP = {
    "subtotal",
    "sub",
    "total",
    "tax",
    "vat",
    "gst",
    "tva",
    "discount",
    "balance",
    "amount",
    "shipping",
    "payment",
    "terms",
    "notes",
    "note",
    "thank",
    "thanks",
    "sales",
    "grand",
    "bank",
    "net",
    "paid",
    "due",
    "signature",
    "sous",
    "remise",
    "rabais",
    "solde",
    "reste",
    "taxe",
    "paiement",
    "conditions",
    "merci",
    "banque",
    "iban",
    "rib",
}  # + French


_CUR = r"(?:US\$|CA\$|A\$|USD|EUR|GBP|MAD|CAD|AUD|CHF|INR|JPY|DHS?|RS\.?|[$€£¥₹])"
_CUR_PRE = re.compile(rf"^(?:[A-Za-z]{{1,3}}[$€£¥₹]|{_CUR})\s*", re.I)
_CUR_SUF = re.compile(rf"\s*{_CUR}$", re.I)


def _bare(t: str) -> tuple[str, bool]:
    """'US$633.36' -> ('633.36', True): the amount without its currency mark, and whether one was there."""
    t = t.strip()
    b = _CUR_SUF.sub("", _CUR_PRE.sub("", t))
    return b, b != t


def _num(t: str) -> bool:
    b, _ = _bare(t)
    return bool(_NUM.match(b)) and "%" not in b


def _money(t: str) -> bool:
    b, had = _bare(t)
    return _num(t) and (had or bool(re.search(r"[.,]\d{1,2}\)?$", b)))


def _fmt(v: float) -> str:
    return f"{v:.2f}"


_PRE_AMT = re.compile(rf"^[-(]?(?:[A-Za-z]{{1,3}}[$€£¥₹]|{_CUR})?\d{{1,3}}$", re.I)
_POST_AMT = re.compile(r"^\d{3}(?:[.,]\d{1,2})?\)?$")


def _clean(words: list[dict]) -> list[dict]:
    """Drop table-grid noise ("|", "_", "[")."""
    ws = []
    for w in words:
        t = w["text"].strip("|¦_[]{}")  # grid lines read as characters; "#", ":", "%" are kept
        if t:
            ws.append({**w, "text": t})
    return ws


def _join_thousands(row: list[dict]) -> list[dict]:
    """Within one text line, join amounts split by a thousands space ("$2" "500.00" -> "$2 500.00")."""
    out: list[dict] = []
    for w in row:
        a = out[-1] if out else None
        if (
            a
            and _PRE_AMT.match(a["text"])
            and _POST_AMT.match(w["text"])
            and abs((a["y0"] + a["y1"]) - (w["y0"] + w["y1"])) <= (a["y1"] - a["y0"])
            and 0 <= w["x0"] - a["x1"] <= 0.8 * (a["y1"] - a["y0"])
        ):
            out[-1] = {
                **a,
                "text": a["text"] + " " + w["text"],
                "x1": w["x1"],
                "y0": min(a["y0"], w["y0"]),
                "y1": max(a["y1"], w["y1"]),
                "conf": min(a.get("conf", 100), w.get("conf", 100)),
            }
        else:
            out.append(w)
    return out


def _lines(words: list[dict]) -> list[dict]:
    words = _clean(words)
    if not words:
        return []
    h = median(max(1.0, w["y1"] - w["y0"]) for w in words)
    out: list[dict] = []
    for w in sorted(words, key=lambda w: ((w["y0"] + w["y1"]) / 2, w["x0"])):
        cy = (w["y0"] + w["y1"]) / 2
        if out and abs(cy - out[-1]["cy"]) <= 0.6 * h:
            out[-1]["words"].append(w)
            out[-1]["cy"] = sum((x["y0"] + x["y1"]) / 2 for x in out[-1]["words"]) / len(out[-1]["words"])
        else:
            out.append({"cy": cy, "words": [w]})
    for ln in out:
        ln["words"] = _join_thousands(sorted(ln["words"], key=lambda w: w["x0"]))
        ln["text"] = " ".join(w["text"] for w in ln["words"])
        ln["x0"] = min(w["x0"] for w in ln["words"])
        ln["x1"] = max(w["x1"] for w in ln["words"])
        ln["y0"] = min(w["y0"] for w in ln["words"])
        ln["y1"] = max(w["y1"] for w in ln["words"])
    return out


def _box(ws: list[dict]) -> list[float]:
    return [
        round(min(w["x0"] for w in ws), 1),
        round(min(w["y0"] for w in ws), 1),
        round(max(w["x1"] for w in ws), 1),
        round(max(w["y1"] for w in ws), 1),
    ]


# --------------------------------------------------------------------------- line items
_CANON = {
    "description": "desc",
    "descriptions": "desc",
    "particulars": "desc",
    "quantity": "qty",
    "unitprice": "price",
    "price": "price",
    "amount": "amount",
    "montant": "amount",
}


def _cat(t: str) -> str | None:
    t = t.lower().strip(":.,#|_[]")
    hit = next((k for k, rx in _HDR.items() if rx.match(t)), None)
    if hit or len(t) < 5:
        return hit
    close = difflib.get_close_matches(t, list(_CANON), n=1, cutoff=0.8)  # OCR typos: "nitprice", "Descripton"
    return _CANON[close[0]] if close else None


_COARSE = {
    "desc": "desc",
    "qty": "qty",
    "price": "price",
    "amount": "amount",
    "taxable": "amount",
    "id": "id",
    "tax": "tax",
    "taxrate": "tax",
    "taxamt": "tax",
}


def _hdr_cats(text: str) -> set[str]:
    """Meaning of one header word, or of a whole header cell ("Unit Price (HT)", "VAT Amount", "Total (TTC)") when the table was read cell by cell."""
    t = text.strip(" *:.,#|_[]~")
    if c := _cat(t):
        return {c}
    if len(t.split()) >= 2 and (k := _COARSE.get(_cell_cat(t))):
        return {k}
    return set()


def _find_header(lines: list[dict]) -> int | None:
    for i, ln in enumerate(lines):
        cats = {c for w in ln["words"] for c in _hdr_cats(w["text"]) if c != "id"}
        if ("desc" in cats and (len(cats) >= 3 or cats & {"price", "amount"})) or len(cats - {"desc"}) >= 3:
            return i
    return None


_TAXWORDS = {"cgst", "sgst", "igst", "gst", "tax", "vat", "tva", "taxe"}


def _cell_cat(text: str) -> str:
    """Meaning of a header cell: id, desc, qty, price, amount, tax, taxrate, taxamt, taxable, hsn, discount, other."""
    t = text.lower()
    w = set(re.findall(r"[a-zà-ÿ]+|%", t))
    if re.fullmatch(r"\W*(sr\W*no|sl\W*no|s\W*no|no|id|ref|sku|pos|nr|#|n°)\W*", t):
        return "id"
    if w & {
        "description",
        "descriptions",
        "item",
        "items",
        "details",
        "detail",
        "particulars",
        "product",
        "products",
        "service",
        "services",
        "designation",
        "libellé",
        "libelle",
        "article",
    }:
        return "desc"
    tax = bool(w & _TAXWORDS) or any(re.fullmatch(r"[a-z]{0,2}gs[ti]", x) for x in w)
    if tax and ("%" in w or "rate" in w):
        return "taxrate"
    if tax and (w & {"amount", "amt", "montant", "value"}):
        return "taxamt"
    if "taxable" in w:
        return "taxable"
    if tax:
        return "tax"
    if w & {"quantity", "qty", "qte", "quantite", "quantité", "hrs", "hours", "units", "pcs", "nos"}:
        return "qty"
    if w & {"price", "rate", "cost", "prix", "pu"}:
        return "price"
    if w & {"amount", "total", "montant", "ext", "subtotal"}:
        return "amount"
    if w & {"hsn", "sac"}:
        return "hsn"
    if w & {"discount", "disc", "remise"}:
        return "discount"
    return "other"


_CANON_KEY = {"desc": "description", "qty": "qty", "price": "unit_price", "amount": "amount", "id": "id"}


def _cell_key(text: str, cat: str) -> str:
    base = _CANON_KEY.get(cat)
    if base:
        return base
    t = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text.lower())  # drop the unit marks "(₹)", "(%)", OCR noise "(96)"
    t = (
        re.sub(r"(?<![\w.])\d{1,2}(?![\w%.])", " ", t) if re.search(r"[a-zà-ÿ]{3}", t) else t
    )  # ... and a mark read as a bare number ("Amount 69")
    t = re.sub(r"[^a-z0-9]+", "_", t).strip("_")
    if cat == "taxrate" and not t.endswith("pct"):
        t += "_pct"
    return t or cat


def _header_block(lines: list[dict], hi: int, width: float) -> tuple[int, int]:
    """Header cells are often 2-3 lines tall ("Unit" / "Price" / "(₹)"): take the lines around the detected one that hold
    only words (no digits) over the same columns."""
    core = lines[hi]
    hh = median(max(1.0, w["y1"] - w["y0"]) for w in core["words"])
    lo, up = core["x0"] - 0.03 * width, core["x1"] + 0.03 * width

    def mark(t: str) -> bool:  # "(₹)" / "(%)" as the OCR may read them: "(96)", "3)", "(8)", "®", "@)"
        return (
            len(t) <= 4
            and bool(re.fullmatch(r"[\(\[]?[\d%®©«»@]{0,3}[\)\]]?", t))
            and bool(re.search(r"[\(\)\[\]®©«»@]", t))
        )

    def ok(ln: dict) -> bool:
        txt = [w["text"] for w in ln["words"]]
        marks = sum(mark(t) for t in txt)
        bare = [t for t in txt if re.search(r"\d", t) and not mark(t)]
        stray = len(bare) <= (1 if marks < 2 else max(1, len(txt) // 4)) and all(
            re.fullmatch(r"\d{1,2}", t) for t in bare
        )  # a unit mark read as a bare number ("69", "7")
        return stray and sum(lo <= (w["x0"] + w["x1"]) / 2 <= up for w in ln["words"]) >= 0.6 * len(ln["words"])

    a = z = hi
    while (
        a > 0
        and len(lines[a - 1]["words"]) >= 2
        and ok(lines[a - 1])
        and lines[a]["y0"] - lines[a - 1]["y1"] <= 1.2 * hh
    ):
        a -= 1
    while z + 1 < len(lines) and ok(lines[z + 1]) and lines[z + 1]["y0"] - lines[z]["y1"] <= 1.2 * hh:
        z += 1
    return a, z


def _columns(block: list[dict]) -> list[dict]:
    hh = median(max(1.0, w["y1"] - w["y0"]) for ln in block for w in ln["words"])
    order = {id(w): (i, w["x0"]) for i, ln in enumerate(block) for w in ln["words"]}
    cl: list[dict] = []
    for w in sorted((w for ln in block for w in ln["words"]), key=lambda w: w["x0"]):
        for c in cl:
            ov = min(w["x1"], c["x1"]) - max(w["x0"], c["x0"])
            if ov > 0.35 * min(w["x1"] - w["x0"], c["x1"] - c["x0"]):
                c["w"].append(w)
                c["x0"] = min(c["x0"], w["x0"])
                c["x1"] = max(c["x1"], w["x1"])
                break
        else:
            cl.append({"x0": w["x0"], "x1": w["x1"], "w": [w]})
    cl.sort(key=lambda c: c["x0"])
    merged: list[dict] = []
    for c in cl:  # two words of one header cell on one line ("UNIT PRICE")
        if (
            merged
            and c["x0"] - merged[-1]["x1"] <= 0.8 * hh
            and {order[id(w)][0] for w in c["w"]} & {order[id(w)][0] for w in merged[-1]["w"]}
        ):
            merged[-1]["w"] += c["w"]
            merged[-1]["x1"] = max(merged[-1]["x1"], c["x1"])
        else:
            merged.append(c)
    for c in merged:
        c["text"] = " ".join(w["text"] for w in sorted(c["w"], key=lambda w: order[id(w)]))
        c["cat"] = _cell_cat(c["text"])
    amount = [c for c in merged if c["cat"] == "amount"]
    for c in amount[:-1]:  # several "total-like" columns: the last one is the line amount
        c["cat"] = "other"
    seen: dict[str, int] = {}
    for c in merged:
        k = _cell_key(c["text"], c["cat"])
        seen[k] = seen.get(k, 0) + 1
        c["key"] = k if seen[k] == 1 else f"{k}_{seen[k]}"
    return merged


def _cdist(w: dict, c: dict) -> float:
    return min(abs(w["x1"] - c["x1"]), abs((w["x0"] + w["x1"]) / 2 - (c["x0"] + c["x1"]) / 2), abs(w["x0"] - c["x0"]))


_PCT = re.compile(r"^\(?\d+(?:[.,]\d+)?\s?%\)?$")


def _extract_by_header(words: list[dict], width: float, height: float, page: int = 1) -> tuple[list[dict], int, dict]:
    """-> (items, index of the last table line, {"columns": [...], "footer": {...}}).
    The header may be several lines tall and have any columns (qty, unit price, HSN, tax %, tax amount, total ...):
    every column becomes a key of the item (qty, description, unit_price, amount + the others under their header name).
    """
    lines = _lines(words)
    hi = _find_header(lines)
    if hi is None:
        return [], -1, {}
    a, z = _header_block(lines, hi, width)
    cols = _columns(lines[a : z + 1])
    left = min(c["x0"] for c in cols)
    desc_c = next((c for c in cols if c["cat"] == "desc"), None)
    if desc_c is not None and not any(c["cat"] == "qty" for c in cols):  # "QTY" misread by the OCR ("ary")
        odd = [c for c in cols if c["cat"] == "other" and c["x1"] <= desc_c["x0"] and len(c["text"]) <= 6]
        if odd:
            odd[0]["cat"], odd[0]["key"] = "qty", "qty"
    id_c = next((c for c in cols if c["cat"] == "id"), None)
    has_qty = any(c["cat"] == "qty" for c in cols)
    nums = [c for c in cols if c["cat"] not in ("desc", "id")]
    h = median(max(1.0, w["y1"] - w["y0"]) for w in words)
    labels = [{"key": c["key"], "label": c["text"], "cat": c["cat"]} for c in cols]
    for k, lab in (("description", "Description"), ("qty", "Qty"), ("unit_price", "Unit price"), ("amount", "Amount")):
        if not any(c["key"] == k for c in cols):
            labels.append({"key": k, "label": lab})

    def assign(ws: list[dict]) -> tuple[dict, list[dict]]:
        cells: dict[str, dict] = {}
        rest: list[dict] = []
        ws = list(ws)
        if id_c is not None and desc_c is not None and ws:
            lead = ws[0]
            if lead["x1"] <= desc_c["x0"] + 1 and lead["x0"] >= id_c["x0"] - 0.05 * width and len(lead["text"]) <= 5:
                cells[id_c["key"]] = lead
                ws = ws[1:]
        for w in ws:
            if _num(w["text"]) or _PCT.match(w["text"]):
                d, c = min(((_cdist(w, c), c) for c in nums), key=lambda x: x[0], default=(1e9, None))
                if c is not None and d <= max(0.7 * (c["x1"] - c["x0"]), 0.04 * width) and c["key"] not in cells:
                    cells[c["key"]] = w
                    continue
            rest.append(w)
        if not has_qty and "qty" not in cells and len(rest) >= 2 and re.fullmatch(r"\d{1,4}", rest[0]["text"]):
            cells["qty"] = rest.pop(0)
        return cells, rest

    items: list[dict] = []
    footer: dict[str, str] = {}
    footer_bbox: list[float] = []
    last_i, prev_cy = z, lines[z]["cy"]
    for j in range(z + 1, len(lines)):
        ln = lines[j]
        ws = ln["words"]
        first = re.sub(r"[^a-z]", "", ws[0]["text"].lower())
        pitch = (items[-1]["_cy"] - items[0]["_cy"]) / (len(items) - 1) if len(items) > 1 else 2.6 * h
        if (
            items
            and first.startswith(("total", "grand", "subtotal"))
            and not _num(ws[0]["text"])
            and ln["x0"] <= left + 0.2 * width
        ):
            cells, _ = assign(ws[1:])  # the "Total" row printed inside the table
            footer = {k: w["text"] for k, w in cells.items()}
            last_i, footer_bbox = j, _box(ws)
            break
        if first in _STOP and not _num(ws[0]["text"]) and ln["x0"] > left + 0.2 * width:
            break
        if ln["cy"] - prev_cy > 2.2 * max(pitch, 2.2 * h):
            break
        if ln["x0"] > left + 0.3 * width:  # a row starting in the right part of the page = totals block
            break
        right = [w for w in ws if w["x0"] > left + 0.3 * width]
        if right and any(_key_of(" ".join(w["text"] for w in seg)) for seg in _segments(right)):
            break  # "Stamp and signature ........ Subtotal 591.00" on one row
        cells, rest = assign(ws)
        desc = " ".join(w["text"] for w in rest).strip()
        if not cells:
            if desc and items and ln["x0"] < left + 0.5 * width:  # wrapped description
                items[-1]["description"] += " " + desc
                bb = items[-1]["bbox"]
                items[-1]["bbox"] = _box([{"x0": bb[0], "y0": bb[1], "x1": bb[2], "y1": bb[3]}] + ws)
                last_i, prev_cy = j, ln["cy"]
                continue
            break
        it = {c["key"]: (cells[c["key"]]["text"] if c["key"] in cells else "") for c in cols if c["cat"] != "desc"}
        it["description"] = desc
        for k in ("qty", "unit_price", "amount"):
            it.setdefault(k, cells[k]["text"] if k in cells else "")
        if "qty" in cells and "qty" not in it:
            it["qty"] = cells["qty"]["text"]
        it = {c["key"]: it.get(c["key"], "") for c in labels if c["key"] in it} | {k: v for k, v in it.items()}
        it.update({"bbox": _box(ws), "page": page, "_cy": ln["cy"]})
        items.append(it)
        last_i, prev_cy = j, ln["cy"]
    return items, last_i, {"columns": labels, "footer": footer, "footer_bbox": footer_bbox}


# --------------------------------------------------------------------------- line items read column by column
# The two readers above work row by row: they cut the page into lines, then give each number of a line to the nearest header column.
# That breaks as soon as a row is not one clean line: a description wrapped on 2-3 lines and centred in its cell (the lines above and
# below the numbers look like rows without numbers and end the table), a header 3 lines tall whose marks are misread (its last line is
# taken for the first row), a number that sits between two columns, a row a few pixels off because of a photo.
# This reader goes the other way. 1) the COLUMNS are found first, from the header AND from the free vertical gaps of the whole table body;
# 2) the ROWS are the groups of numbers that share a height (the numbers are one line, the descriptions may be many);
# 3) every other word goes to the row it is vertically closest to and to the column it is horizontally inside.
def _column_cuts(cols: list[dict], body: list[dict]) -> list[float]:
    """x position that separates every column from the next one.
    Header cells are centred over their column but the text under them is left- or right-aligned, so the header alone cannot place the cuts.
    The words of the table body are merged into vertical clusters (x ranges that no word of any row leaves free); the clusters, left to right,
    are given to the columns, left to right, so that every cluster sits as close as possible to the header of its column (dynamic programming).
    The cut between two columns is then halfway between the last cluster of the left one and the first of the right one.  No body: halfway between header centres.
    """
    centres = [(c["x0"] + c["x1"]) / 2 for c in cols]
    occ: list[list[float]] = []
    for lo, hi in sorted((w["x0"], w["x1"]) for w in body):
        if occ and lo <= occ[-1][1] + 0.5:
            occ[-1][1] = max(occ[-1][1], hi)
        else:
            occ.append([lo, hi])
    n, m = len(cols), len(occ)
    if not m:
        return [(a + b) / 2 for a, b in zip(centres, centres[1:])]
    near = lambda lo, hi, c: max(
        0.0, max(lo, c["x0"]) - min(hi, c["x1"])
    )  # distance between a cluster and a header cell (0 = they overlap)

    def cost(j: int, k0: int, k1: int) -> float:
        c = cols[j]
        if k1 == k0:
            return 0.6 * (c["x1"] - c["x0"]) + 10.0  # a column without data
        return near(occ[k0][0], occ[k1 - 1][1], c) + 0.5 * sum(occ[t + 1][0] - occ[t][1] for t in range(k0, k1 - 1))

    INF = 1e18
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for j in range(1, n + 1):
        for k in range(m + 1):
            for k0 in range(k + 1):
                v = dp[j - 1][k0] + cost(j - 1, k0, k) if dp[j - 1][k0] < INF else INF
                if v < dp[j][k]:
                    dp[j][k], back[j][k] = v, k0
    groups: list[tuple[int, int]] = []
    k = m
    for j in range(n, 0, -1):
        groups.append((back[j][k], k))
        k = back[j][k]
    groups.reverse()
    ref = [
        (occ[k0][0], occ[k1 - 1][1]) if k1 > k0 else (cols[j]["x0"], cols[j]["x1"]) for j, (k0, k1) in enumerate(groups)
    ]
    cuts = [(ref[i][1] + ref[i + 1][0]) / 2 for i in range(n - 1)]
    for i in range(1, len(cuts)):  # the cuts stay in order
        cuts[i] = max(cuts[i], cuts[i - 1] + 0.5)
    return cuts


def _cell_text(ws: list[dict], h: float) -> str:
    out: list[list[dict]] = []
    for w in sorted(ws, key=lambda w: (w["y0"] + w["y1"]) / 2):
        cy = (w["y0"] + w["y1"]) / 2
        if out and abs(cy - sum((x["y0"] + x["y1"]) / 2 for x in out[-1]) / len(out[-1])) <= 0.6 * h:
            out[-1].append(w)
        else:
            out.append([w])
    return " ".join(w["text"] for ln in out for w in sorted(ln, key=lambda w: w["x0"])).strip()


_LOOKALIKE = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "D": "0",
        "S": "5",
        "s": "5",
        "B": "8",
        "I": "1",
        "l": "1",
        "|": "1",
        "Z": "2",
        "z": "2",
        "G": "6",
    }
)


def _repair_number(t: str) -> str | None:
    """A number the OCR read with letters in it ("S00", "2s", "BS0"): only used for a word that stands in a column of numbers, where it can only be a number."""
    core = t.strip(".,:;()[]'\"`~_-\u2014\u2013=")
    if not core or not re.fullmatch(r"[0-9OoDSsBIl|ZzG.,]+", core):
        return None
    if not any(c.isalpha() or c == "|" for c in core) or not any(
        c.isdigit() for c in core
    ):  # nothing to repair / no digit to anchor on
        return None
    fixed = core.translate(_LOOKALIKE)
    return fixed if _num(fixed) else None


def _strips(words: list[dict], h: float) -> list[dict]:
    """Vertical strips of the numbers of the table: x ranges that no number of any row leaves free. A strip is a column of data."""
    out: list[dict] = []
    for w in sorted(words, key=lambda w: w["x0"]):
        if out and w["x0"] <= out[-1]["x1"] + 0.5 * h:
            out[-1]["w"].append(w)
            out[-1]["x1"] = max(out[-1]["x1"], w["x1"])
        else:
            out.append({"x0": w["x0"], "x1": w["x1"], "w": [w]})
    return out


def _name_strips(strips: list[dict], cols: list[dict], rows_n: int, numeric, first_of) -> None:
    """Give every strip its role (cat) and key. The numbers come first: a header that is small or blurred is often garbled, and one garbled cell
    can sit over two columns. So: a strip of 1, 2, 3 ... is the row number, a strip of percentages is a tax rate, quantity x unit price = another strip
    gives the quantity, the unit price and the taxable value, the last strip is the amount of the row. The header then names what is left, and only
    a header cell that sits over exactly one strip names it. When the numbers do not tell (no quantity x price relation) the header decides.
    """
    for st in strips:
        st["cat"], st["key"], st["text"] = None, None, ""
    idx = {id(st): i for i, st in enumerate(strips)}
    vals = lambda st: [first_of(r, st) for r in range(rows_n)]
    free = lambda: [st for st in strips if st["cat"] is None]

    # header cells that sit over exactly one strip (and the strip under it)
    def reach(
        c: dict,
    ) -> list[
        int
    ]:  # the strips under a header cell; a cell a few pixels beside its numbers (right-aligned digits) still names them
        ov = [i for i, st in enumerate(strips) if min(st["x1"], c["x1"]) - max(st["x0"], c["x0"]) > 0]
        if ov:
            return ov
        gaps = sorted((max(st["x0"] - c["x1"], c["x0"] - st["x1"]), i) for i, st in enumerate(strips))
        return [gaps[0][1]] if gaps and gaps[0][0] <= 2.5 * h_hdr else []

    h_hdr = median([c["x1"] - c["x0"] for c in cols]) / 6.0 if cols else 10.0
    over = [reach(c) for c in cols]
    head: dict[int, int] = {}
    for j, c in enumerate(cols):
        if c["cat"] != "desc" and len(over[j]) == 1:
            i = over[j][0]
            if i not in head or (c["x1"] - c["x0"]) < (cols[head[i]]["x1"] - cols[head[i]]["x0"]):
                head[i] = j
    # 1. the row numbers: 1, 2, 3 ...
    v0 = [_val(x) for x in vals(strips[0])]
    if rows_n >= 2 and None not in v0 and v0 == [float(i) for i in range(1, rows_n + 1)]:
        strips[0]["cat"], strips[0]["key"] = "id", "id"
    elif strips[0] in [strips[i] for i in head] and cols[head[0]]["cat"] == "id":
        strips[0]["cat"], strips[0]["key"] = "id", "id"
    # 2. percentages
    for st in free():
        t = [x for x in vals(st) if x]
        if t and all("%" in x for x in t):
            j = head.get(idx[id(st)])
            st["cat"] = "taxrate"
            st["key"], st["text"] = (
                (cols[j]["key"], cols[j]["text"])
                if j is not None and cols[j]["cat"] in ("taxrate", "tax")
                else ("tax_pct", "")
            )
    # 3. quantity x unit price = another strip
    cand = [st for st in free()]
    best = None
    for qq in cand:
        for pp in cand:
            for tt in cand:
                if len({id(qq), id(pp), id(tt)}) < 3 or not (qq["x0"] < pp["x0"] < tt["x0"]):
                    continue
                n = ok = real = 0
                for r in range(rows_n):
                    x, y, z = _val(first_of(r, qq)), _val(first_of(r, pp)), _val(first_of(r, tt))
                    if None in (y, z) or not y:
                        continue
                    ys = (
                        [y, y / 100.0] if not re.search(r"[.,]", first_of(r, pp)) and y >= 1000 else [y]
                    )  # a price that lost its decimal point
                    tol = max(0.011, 0.006 * abs(z))
                    if x is None:  # the quantity was not read: 1, when the price is the amount
                        n += 1
                        ok += any(abs(v - z) <= tol for v in ys)
                    elif x:
                        n += 1
                        real += 1
                        ok += any(abs(x * v - z) <= tol for v in ys)
                if (
                    n >= min(2, rows_n)
                    and ok == n
                    and real >= 1
                    and (best is None or (n, -(tt["x0"] - pp["x0"])) > best[0])
                ):
                    best = ((n, -(tt["x0"] - pp["x0"])), qq, pp, tt)
    if best:
        _, qq, pp, tt = best
        qq["cat"], qq["key"] = "qty", "qty"
        pp["cat"], pp["key"] = "price", "unit_price"
        tt["cat"], tt["key"] = "taxable", "taxable_value"
    else:  # the numbers do not tell: the header decides (as the row reader does)
        for i, j in head.items():
            if strips[i]["cat"] is None and cols[j]["cat"] in ("qty", "price", "amount", "taxable", "id"):
                strips[i]["cat"], strips[i]["key"] = (
                    cols[j]["cat"],
                    {"qty": "qty", "price": "unit_price", "amount": "amount", "taxable": "taxable_value", "id": "id"}[
                        cols[j]["cat"]
                    ],
                )
    # 3b. the tax amount of a rate: the strip after it that holds taxable value x rate on every row (CGST 9 % -> 450 on 5000)
    tx = next((st for st in strips if st["cat"] == "taxable"), None)
    for rs in [st for st in strips if st["cat"] == "taxrate"]:
        for st in strips:
            if st["cat"] is not None or st["x0"] <= rs["x1"]:
                continue
            n = ok = 0
            for r in range(rows_n):
                base = _val(first_of(r, tx)) if tx is not None else None
                rate, v = _val(first_of(r, rs).replace("%", "")), _val(first_of(r, st))
                if None in (base, rate, v):
                    continue
                n += 1
                ok += abs(base * rate / 100.0 - v) <= max(0.011, 0.006 * abs(v))
            if n and ok == n:
                j = head.get(idx[id(st)])
                st["cat"] = "taxamt"
                st["key"], st["text"] = (
                    (cols[j]["key"], cols[j]["text"])
                    if j is not None and cols[j]["cat"] in ("taxamt", "tax")
                    else ("tax_amount", "")
                )
                break
    # 4. the amount of the row: the last strip that is not a rate
    if not any(st["cat"] == "amount" for st in strips):
        last = next((st for st in reversed(strips) if st["cat"] in (None, "taxable")), None)
        if last is not None and last is not strips[0]:
            last["cat"], last["key"] = "amount", "amount"
    # 5. the header names what is left
    for i, st in enumerate(strips):
        if st["cat"] is None and i in head:
            c = cols[head[i]]
            st["cat"], st["key"], st["text"] = c["cat"], c["key"], c["text"]
    seen: dict[str, int] = {}
    for i, st in enumerate(strips):
        if st["cat"] is None:
            st["cat"], st["key"] = "other", f"col_{i + 1}"
        seen[st["key"]] = seen.get(st["key"], 0) + 1
        if seen[st["key"]] > 1:
            st["key"] = f"{st['key']}_{seen[st['key']]}"


def _near_text(read: str, want: float) -> bool:
    """The text that was read differs from the expected number by one character at most (a substitution, a missing or an extra digit): an OCR slip, not another number."""
    a = re.sub(r"[^0-9A-Za-z$]", "", read or "")
    forms = {f"{want:.2f}".rstrip("0").rstrip("."), f"{want:.0f}", f"{want:.2f}".replace(".", "")}
    if a in forms:  # it IS that number
        return False
    for w in forms:
        if not a or not w:
            continue
        if len(a) == len(w) and sum(x != y for x, y in zip(a, w)) <= 1:
            return True
        if abs(len(a) - len(w)) == 1 and any(
            a == w[:i] + w[i + 1 :] or w == a[:i] + a[i + 1 :] for i in range(max(len(a), len(w)))
        ):
            return True
    return False


def _repair_plain_row(n: int, it: dict) -> list[str]:
    """A row without tax on a small or blurred page: the OCR loses the one-digit quantity, the decimal point of a price, the last digit of an amount.
    quantity x unit price = amount says what was there, but only when the read value is close to it: a quantity of 1 when the unit price IS the amount,
    a unit price 100 times too big (no decimal point), an amount within 0.5 % of quantity x unit price. What was repaired is returned (the screen shows it).
    """
    out: list[str] = []
    q, p, a = _val(str(it.get("qty", ""))), _val(str(it.get("unit_price", ""))), _val(str(it.get("amount", "")))
    if p is None or a is None or not p:
        return out
    tol = lambda v: max(0.011, 0.006 * abs(v))
    p_txt = str(it.get("unit_price", ""))
    qs = [q] if q is not None else [1.0]
    if (
        not re.search(r"[.,]", p_txt)
        and p >= 1000
        and not any(abs(x * p - a) <= tol(a) for x in qs)
        and any(abs(x * p / 100.0 - a) <= tol(a) for x in qs)
    ):  # "34500" for 345.00
        it["unit_price"] = f"{p / 100.0:.2f}"
        p = p / 100.0
        out.append(f"row {n}: unit price {p_txt} -> {it['unit_price']}")
    if q is None:
        for cand in (
            1.0,
            float(round(a / p)) if 1 <= round(a / p) <= 100 else None,
        ):  # a small whole quantity: 1 when the price is the amount, else amount / price
            if cand and abs(cand * p - a) <= tol(a):
                it["qty"] = f"{cand:g}"
                q = cand
                out.append(f"row {n}: quantity (not read) -> {cand:g}")
                break
    if q is None:
        return out
    if abs(a - q * p) > 0.011 and abs(a - q * p) <= 0.005 * abs(q * p):  # "245.9" for 246.00
        it["amount"], was = f"{q * p:.2f}", it.get("amount")
        out.append(f"row {n}: amount {was} -> {it['amount']}")
    return out


def _repair_rows(items: list[dict]) -> list[str]:
    """Repair, from the arithmetic of a row, an amount or a taxable value that the OCR damaged ("$900" for 5900, "590" for 5900). Only when the repaired number
    differs from what was read by one character: a row that really adds up differently is left alone. -> what was repaired, for the warning.
    """
    out: list[str] = []
    for n, it in enumerate(items, 1):
        q, p = _val(str(it.get("qty", ""))), _val(str(it.get("unit_price", "")))
        taxes = [
            v
            for k, x in it.items()
            if re.search(r"tax(?!able)|vat|gst|tva", k)
            and not re.search(r"rate|pct|taxable", k)
            and "%" not in str(x)
            and (v := _val(str(x))) is not None
        ]
        if q is None or p is None:
            if (
                p is not None and q is None
            ):  # quantity not read: a row without tax may still say it (the unit price equals the amount)
                out += _repair_plain_row(n, it)
            continue
        t_read = it.get("taxable_value")
        if (
            t_read not in (None, "")
            and (_val(str(t_read)) is None or abs(_val(str(t_read)) - q * p) > max(0.011, 0.006 * q * p))
            and _near_text(str(t_read), q * p)
        ):
            out.append(f"row {n}: taxable value {t_read} -> {_fmt(q * p)}")
            it["taxable_value"] = _fmt(q * p)
        a = _val(str(it.get("amount", "")))
        rates = [
            v
            for k, x in it.items()
            if re.search(r"tax(?!able)|vat|gst|tva", k)
            and (re.search(r"rate|pct", k) or "%" in str(x))
            and (v := _val(str(x).replace("%", ""))) is not None
        ]
        if (
            not taxes and not rates
        ):  # rows without tax: quantity x unit price = amount (and the printed subtotal, _check_items)
            out += _repair_plain_row(n, it)
            continue
        exact = (
            [q * p] + ([q * p + sum(taxes)] if taxes else []) + ([q * p * (1 + sum(rates) / 100.0)] if rates else [])
        )
        if a is not None and any(abs(a - e) <= 0.011 for e in exact):  # the amount is exactly what the row says
            continue
        if (
            a is None and taxes and not re.search(r"\d", str(it.get("amount", "")))
        ):  # no amount read: quantity x unit price + the taxes of the row
            want = q * p + sum(taxes)
            txt = f"{want:.0f}" if want == int(want) else _fmt(want)
            out.append(f"row {n}: amount (not read) -> {txt}")
            it["amount"] = txt
            continue
        for want in ([q * p + sum(taxes)] if taxes else []) + [q * p]:
            if _near_text(str(it.get("amount", "")), want):
                txt = (
                    f"{want:.0f}"
                    if want == int(want) and not re.search(r"[.,]\d{2}$", str(it.get("amount", "")))
                    else _fmt(want)
                )
                out.append(f"row {n}: amount {it['amount']} -> {txt}")
                it["amount"] = txt
                break
    return out


def _extract_by_columns(words: list[dict], width: float, height: float, page: int = 1) -> tuple[list[dict], int, dict]:
    """-> (items, index of the last table line, {"columns", "footer", "footer_bbox"}), the same triple as _extract_by_header.
    The columns come from the DATA (the vertical strips of the numbers of the rows); the header only gives them their names, and what it cannot name
    (a small or blurred header) is named from the numbers (_name_strips). When no header can be read at all, the table is found from its numbers.
    """
    lines = _lines(words)
    if not words or not lines:
        return [], -1, {}
    h = median(max(1.0, w["y1"] - w["y0"]) for w in words)
    hi = _find_header(lines)
    if hi is not None:
        a, z = _header_block(lines, hi, width)
        cols = _columns(lines[a : z + 1])
        if len(cols) >= 3:
            got = _read_columns(lines, z, cols, width, page, h)
            if got[0]:
                return got
    nums = lambda ln: sum(_num(w["text"]) or bool(_PCT.match(w["text"])) for w in ln["words"])
    for d0 in [i for i, ln in enumerate(lines) if nums(ln) >= 3 and not _totals_lead(ln)][
        :4
    ]:  # no readable header: the first rows that look like rows of a table
        got = _read_columns(lines, d0 - 1, [], width, page, h, headerless=True)
        if len(got[0]) >= 2:
            return got
    return [], -1, {}


_TOTALS_LEAD = _TAXWORDS | {"subtotal", "total", "grandtotal", "salestax", "shipping", "freight"}


def _totals_lead(ln: dict) -> bool:
    """A line that starts like a line of the totals block (Subtotal, Sales Tax 6%, Tax, Total ...): without a header it is not the first row of a table of goods,
    otherwise the totals block itself would be read as a table and the totals searched after it."""
    lead = [re.sub(r"[^a-z]", "", w["text"].lower()) for w in ln["words"][:2]]
    return bool(lead) and (lead[0] in _TOTALS_LEAD or "".join(lead) in _TOTALS_LEAD)


def _read_columns(
    lines: list[dict], z: int, cols: list[dict], width: float, page: int, h: float, headerless: bool = False
) -> tuple[list[dict], int, dict]:
    """The table that starts on line z + 1 (z = the last line of its header, or the line before the first row when there is no header)."""
    numeric = lambda w: _num(w["text"]) or bool(_PCT.match(w["text"]))
    left = min(c["x0"] for c in cols) if cols else min(w["x0"] for ln in lines[z + 1 : z + 4] for w in ln["words"])
    top0 = lines[z]["y1"] if z >= 0 else -1e18
    cy0 = (
        lines[z + 1]["cy"] if headerless else lines[z]["cy"]
    )  # without a header the first row may be far from the text above it
    # 1. the lines that can belong to the table (until its "Total" row, a totals block, a far gap)
    cut0 = _column_cuts(cols, []) if cols else []
    cat_of = lambda w: cols[sum((w["x0"] + w["x1"]) / 2 >= c for c in cut0)]["cat"]

    def data_row(
        ws: list[dict],
    ) -> bool:  # a quantity AND a unit price on one line: a row of goods, not the "Total" row
        if not cols:
            return False
        got = {cat_of(w) for w in ws if _num(w["text"])}
        return "qty" in got and "price" in got

    body_ix: list[int] = []
    footer_ix, prev_cy = None, cy0
    for j in range(z + 1, len(lines)):
        ln = lines[j]
        ln["words"] = _merge_currency([_unpunct(w) for w in ln["words"]])
        ws = ln["words"]
        if not ws:
            continue
        lead = next(
            (w for w in ws[:2] if len(re.sub(r"[^A-Za-z]", "", w["text"])) >= 2), ws[0]
        )  # "= TOTAL4": the OCR put a mark before the word
        first = re.sub(r"[^a-z]", "", lead["text"].lower())
        if (
            body_ix
            and first.startswith(("total", "grand", "subtotal"))
            and not _num(lead["text"])
            and ln["x0"] <= left + 0.2 * width
            and not data_row(ws)
        ):
            footer_ix = j
            break
        if first in _STOP and not _num(lead["text"]) and ln["x0"] > left + 0.2 * width:
            break
        if ln["x0"] > left + 0.3 * width or ln["cy"] - prev_cy > 8 * h:
            break
        right = [w for w in ws if w["x0"] > left + 0.3 * width]
        if right and any(_key_of(" ".join(w["text"] for w in seg)) for seg in _segments(right)):
            break
        body_ix.append(j)
        prev_cy = ln["cy"]
    body = [w for j in body_ix for w in lines[j]["words"]]
    if not body:
        return [], -1, {}
    # 2. the rows: the numbers that share a height (the numbers are one line, a description may be many).
    #    A number right after a word, at a word-space distance, belongs to the description ("Item 1", "Product 2"): it is not a column of numbers.
    glued: set[int] = set()
    for j in body_ix:
        ws = sorted(lines[j]["words"], key=lambda w: w["x0"])
        for a, b in zip(ws, ws[1:]):
            if (
                numeric(b)
                and len(re.sub(r"[^A-Za-z]", "", a["text"])) >= 2
                and not numeric(a)
                and 0 <= b["x0"] - a["x1"] <= 0.8 * h
            ):
                glued.add(id(b))
    anchors = sorted((w for w in body if numeric(w) and id(w) not in glued), key=lambda w: (w["y0"] + w["y1"]) / 2)
    rows: list[dict] = []
    for w in anchors:
        cy = (w["y0"] + w["y1"]) / 2
        if rows and abs(cy - rows[-1]["cy"]) <= 0.7 * h:
            rows[-1]["w"].append(w)
            rows[-1]["cy"] = sum((x["y0"] + x["y1"]) / 2 for x in rows[-1]["w"]) / len(rows[-1]["w"])
        else:
            rows.append({"cy": cy, "w": [w]})
    rows = [r for r in rows if len(r["w"]) >= 2]
    if not rows:
        return [], -1, {}
    if len(rows) > 2:  # a gap much larger than the row pitch = the table is over
        d = [y["cy"] - x["cy"] for x, y in zip(rows, rows[1:])]
        cut = next((i for i, g in enumerate(d) if g > 3.0 * max(median(d), 1.5 * h)), None)
        rows = rows if cut is None else rows[: cut + 1]
    cys = [r["cy"] for r in rows]
    pitch = median([y - x for x, y in zip(cys, cys[1:])]) if len(cys) > 1 else 2.6 * h
    tops = [top0] + [(x + y) / 2 for x, y in zip(cys, cys[1:])]
    bots = tops[1:] + [cys[-1] + 0.6 * pitch]
    # 3. the columns: vertical strips of the numbers of the rows; the ones that appear on too few rows are noise
    row_of = lambda w: next((i for i in range(len(rows)) if tops[i] <= (w["y0"] + w["y1"]) / 2 < bots[i]), None)
    inrow = [(w, row_of(w)) for w in anchors]
    inrow = [(w, r) for w, r in inrow if r is not None]
    strips = _strips([w for w, _ in inrow], h)
    for st in strips:
        st["rows"] = {r for w, r in inrow if st["x0"] - 1 <= (w["x0"] + w["x1"]) / 2 <= st["x1"] + 1}
    strips = [st for st in strips if len(st["rows"]) >= max(1, (len(rows) + 1) // 2)]
    if len(strips) < 2:
        return [], -1, {}
    which = lambda w: next(
        (i for i, st in enumerate(strips) if st["x0"] - 1 <= (w["x0"] + w["x1"]) / 2 <= st["x1"] + 1), None
    )
    cell: list[dict[int, dict]] = [{} for _ in rows]  # row -> strip -> the number
    for w, r in inrow:
        i = which(w)
        if i is not None and (i not in cell[r] or w["x0"] < cell[r][i]["x0"]):
            cell[r][i] = w
    for w in body:  # a word in a column of numbers that the OCR read with letters ("S00") is that number
        r, i = row_of(w), which(w)
        if (
            r is not None
            and i is not None
            and i not in cell[r]
            and not numeric(w)
            and (fx := _repair_number(w["text"]))
        ):
            cell[r][i] = {**w, "text": fx}
    first_of = lambda r, st: cell[r][strips.index(st)]["text"] if strips.index(st) in cell[r] else ""
    _name_strips(strips, cols, len(rows), numeric, first_of)
    if headerless and not (any(st["cat"] == "qty" for st in strips) and any(st["cat"] == "price" for st in strips)):
        return (
            [],
            -1,
            {},
        )  # no header and no quantity x price relation: nothing says these numbers are the rows of a table
    # 4. every other word is the description of the row it is vertically closest to; the description column is the free gap between the number columns
    #    that the header calls "description", else the widest one (before the first column, or between two columns: "Qty | Description | Unit price | Amount")
    left_edge = min(w["x0"] for w in body) - 1
    gaps = [(left_edge, strips[0]["x0"])] + [(a["x1"], b["x0"]) for a, b in zip(strips, strips[1:])]
    dcols = [c for c in cols if c["cat"] == "desc"]
    if dcols:
        gap = max(gaps, key=lambda g: min(g[1], dcols[0]["x1"]) - max(g[0], dcols[0]["x0"]))
        if min(gap[1], dcols[0]["x1"]) - max(gap[0], dcols[0]["x0"]) <= 0:
            gap = max(gaps, key=lambda g: g[1] - g[0])
    else:
        gap = max(gaps, key=lambda g: g[1] - g[0])
    dwords: list[list[dict]] = [[] for _ in rows]
    for w in body:
        r = row_of(w)
        if r is None or which(w) is not None:
            continue
        if gap[0] - 2 <= (w["x0"] + w["x1"]) / 2 <= gap[1] + 2 and re.search(r"[A-Za-z0-9]", w["text"]):
            dwords[r].append(w)
    labels = [{"key": st["key"], "label": st["text"] or st["key"], "cat": st["cat"]} for st in strips]
    labels.insert(
        1 if labels and labels[0]["cat"] == "id" else 0, {"key": "description", "label": "Description", "cat": "desc"}
    )
    for k, lab in (("qty", "Qty"), ("unit_price", "Unit price"), ("amount", "Amount")):
        if not any(c["key"] == k for c in labels):
            labels.append({"key": k, "label": lab})
    items: list[dict] = []
    for r, row in enumerate(rows):
        it = {st["key"]: (cell[r][i]["text"] if i in cell[r] else "") for i, st in enumerate(strips)}
        it["description"] = _cell_text(dwords[r], h)
        for k in ("qty", "unit_price", "amount"):
            it.setdefault(k, "")
        every = dwords[r] + list(cell[r].values())
        it.update({"bbox": _box(every), "page": page, "_cy": row["cy"]})
        items.append(it)
    last_i = max((j for j in body_ix if lines[j]["cy"] < bots[-1]), default=z)
    footer: dict[str, str] = {}
    footer_bbox: list[float] = []
    if footer_ix is not None and last_i >= max(
        (j for j in body_ix if lines[j]["cy"] < bots[-1] + 0.4 * pitch), default=z
    ):
        fl = lines[footer_ix]
        for w in fl["words"][1:]:
            i = which(w)
            if numeric(w) and i is not None and strips[i]["cat"] != "id":
                footer.setdefault(strips[i]["key"], w["text"])
        footer_bbox, last_i = _box(fl["words"]), footer_ix
    # the "Total" row of the table, when its label was misread ("fotal") or is missing: below the rows of goods, without quantity or unit price
    last_real = max((i for i, it in enumerate(items) if it.get("qty") and it.get("unit_price")), default=-1)
    if last_real >= 0:
        for i in range(len(items) - 1, last_real, -1):
            it = items[i]
            d = re.sub(r"[^a-z]", "", str(it.get("description", "")).lower())
            if not (it.get("qty") or it.get("unit_price")) and (
                not d
                or SequenceMatcher(None, d, "total").ratio() >= 0.7
                or SequenceMatcher(None, d, "subtotal").ratio() >= 0.7
            ):
                if not footer:
                    footer = {
                        k: v
                        for k, v in it.items()
                        if k not in ("description", "bbox", "page", "_cy", "id", "qty", "unit_price") and v
                    }
                    footer_bbox = it["bbox"]
                items.pop(i)
    return items, last_i, {"columns": labels, "footer": footer, "footer_bbox": footer_bbox}


# --------------------------------------------------------------------------- line items read from the data itself
# The header-driven reader above needs the header row to be read correctly and the columns to sit under their header.
# This one does not: it finds the block of rows that end with numbers, clusters those numbers into columns, and finds
# which column is the quantity, the unit price and the amount by arithmetic (qty x price = amount), whatever the header says.
_ISNUM = lambda t: _num(t) or bool(_PCT.match(t))
_TOTAL_WORDS = {
    "subtotal",
    "sub",
    "total",
    "grand",
    "balance",
    "net",
    "discount",
    "shipping",
    "tax",
    "vat",
    "gst",
    "tva",
    "amount",
    "sous",
    "remise",
    "rabais",
    "solde",
    "reste",
    "taxe",
    "montant",
}  # + French


def _val(t: str) -> float | None:
    b, _ = _bare(t)
    s = re.sub(r"[^\d.,\-()]", "", b)
    neg = s.startswith(("(", "-"))
    s = s.strip("()-")
    if not re.search(r"\d", s):
        return None
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".") if re.search(r",\d{1,2}$", s) else s.replace(",", "")
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


_CUR_ONLY = re.compile(rf"^{_CUR}$", re.I)


def _merge_currency(ws: list[dict]) -> list[dict]:
    """ "421.08" "MAD" -> "421.08 MAD" and "$" "464.75" -> "$ 464.75": a currency mark printed apart from its amount belongs to it."""
    out: list[dict] = []
    for w in ws:
        if out and _CUR_ONLY.match(w["text"]) and _num(out[-1]["text"]) and not _CUR_ONLY.match(out[-1]["text"]):
            a = out.pop()
            out.append({**a, "text": a["text"] + " " + w["text"], "x1": max(a["x1"], w["x1"])})
        elif out and _CUR_ONLY.match(out[-1]["text"]) and _num(w["text"]):
            a = out.pop()
            out.append({**w, "text": a["text"] + w["text"], "x0": min(a["x0"], w["x0"])})
        else:
            out.append(w)
    return out


def _junk(t: str) -> bool:
    """A cell the OCR could not read (a "9%" read as "Ho" or "vay"): short and not a number."""
    return len(t) <= 3 and not _ISNUM(t)


_STRAY = re.compile(r"^(?:[\u2014\u2013~_|'\"`]+-?|--+)(?=[$€£¥₹(]?\d)|(?<=\d)[\u2014\u2013~_|'\"`]+$")


def _unpunct(w: dict) -> dict:
    """Specks the OCR glued to a number (\u2014-18,360.33, 12.50~) are not part of it."""
    t = _STRAY.sub("", w["text"])
    return {**w, "text": t} if t != w["text"] and t else w


def _tail(ws: list[dict]) -> tuple[list[dict], list[dict]]:
    """The run of numbers at the end of a text line. One or two unreadable cells inside the run (see _junk) do not end it."""
    k = len(ws)
    while k > 0:
        if _ISNUM(ws[k - 1]["text"]):
            k -= 1
            continue
        j = k
        while j > 0 and k - j < 2 and _junk(ws[j - 1]["text"]):
            j -= 1
        if j < k and j > 0 and _ISNUM(ws[j - 1]["text"]) and k < len(ws):
            k = j  # junk sits between two numbers: part of the number run
            continue
        break
    return ws[:k], ws[k:]


def _is_total_line(head: list[dict], tail: list[dict]) -> bool:
    if not head:
        return False
    first = re.sub(r"[^a-z]", "", head[0]["text"].lower())
    if first in ("total", "subtotal", "grandtotal") and len(head) <= 3:
        return True  # a "Total" row closes the table, however many columns it fills
    if first not in _TOTAL_WORDS or len(tail) > 2 or len(head) > 3:
        return False
    return "total" in first or len(head) == 1 or any(c in w["text"] for w in head for c in ":%(")


def _row_consistent(it: dict, a: float, q: float, p: float) -> bool:
    """qty x unit price = amount, or (tax tables) qty x unit price + the row's tax amount = amount, or qty x unit price x (1 + rate) = amount."""
    tol = max(0.011, 0.006 * abs(a))
    if abs(q * p - a) <= tol:
        return True
    tax_amt = [
        v
        for k, x in it.items()
        if re.search(r"tax(?!able)|vat|gst|tva", k)
        and not re.search(r"rate|pct|taxable", k)
        and "%" not in str(x)
        and (v := _val(str(x))) is not None
    ]
    rates = [
        v
        for k, x in it.items()
        if re.search(r"tax(?!able)|vat|gst|tva", k)
        and re.search(r"rate|pct", k)
        and (v := _val(str(x).replace("%", ""))) is not None
    ]
    return (
        any(abs(q * p + t - a) <= tol for t in tax_amt)
        or any(abs(q * p * (1 + r / 100.0) - a) <= tol for r in rates)
        or (len(tax_amt) > 1 and abs(q * p + sum(tax_amt) - a) <= tol)
        or (len(rates) > 1 and abs(q * p * (1 + sum(rates) / 100.0) - a) <= tol)
    )  # CGST + SGST


def _score_items(items: list[dict]) -> float:
    s = 0.0
    for it in items:
        a, q, p = _val(it.get("amount", "")), _val(it.get("qty", "")), _val(it.get("unit_price", ""))
        s += 1 if a is not None else -1
        if None not in (a, q, p) and _row_consistent(it, a, q, p):
            s += 2
        if re.search(r"\d[.,]\d{2}\b", it.get("description", "")):
            s -= 2
    return s


def _extract_by_data(words: list[dict], width: float, height: float, page: int = 1) -> tuple[list[dict], int, dict]:
    lines = _lines(words)
    if len(lines) < 3:
        return [], -1, {}
    h = median(max(1.0, w["y1"] - w["y0"]) for w in words)
    info = []
    for ln in lines:
        ln["words"] = _merge_currency([_unpunct(w) for w in ln["words"]])
        head, tail = _tail(ln["words"])
        info.append((head, tail, _is_total_line(head, tail)))
    # 1. blocks of consecutive rows that end with at least two numbers (wrapped description lines may sit between them)
    blocks, cur, prev_cy = [], None, None
    for i, (head, tail, tot) in enumerate(info):
        ln = lines[i]
        row = (not tot) and bool(head) and len(tail) >= 2
        # how far apart table rows may be: from the pitch seen so far (rows with wrapped cells are much taller than the text)
        lim = max(3.8 * h, 1.7 * median(cur["gaps"])) if cur is not None and cur.get("gaps") else 6.0 * h
        near = prev_cy is not None and ln["cy"] - prev_cy <= lim
        if row and cur is not None and near:
            cur.setdefault("gaps", []).append(ln["cy"] - prev_cy)
            cur["rows"].append(i)
            cur["last"] = i
            prev_cy = ln["cy"]
        elif row:
            cur = {"rows": [i], "last": i}
            blocks.append(cur)
            prev_cy = ln["cy"]
        elif (
            cur is not None
            and near
            and not tot
            and head
            and not tail
            and ln["x0"] < lines[cur["rows"][0]]["x0"] + 0.5 * width
        ):
            cur.setdefault("wraps", {}).setdefault(cur["rows"][-1], []).append(i)
            cur["last"] = i
            prev_cy = ln["cy"]
        else:
            cur = None
    good = []
    for b in blocks:
        n = len(b["rows"])
        after_total = any(info[j][2] for j in range(b["last"] + 1, min(len(lines), b["last"] + 9)))
        money = sum(any(_money(w["text"]) for w in info[i][1]) for i in b["rows"])
        if (n >= 2 or after_total) and (after_total or n >= 3 or money >= 0.5 * n) and money >= 1:
            good.append(b)
    if not good:
        return [], -1, {}
    blk = max(good, key=lambda b: (len(b["rows"]), b["rows"][0] * -1))
    rows = blk["rows"]
    n = len(rows)
    # 2. the leading number of each row: a running index (id) or a quantity printed before the description
    lead_re = re.compile(r"\d{1,3}[.)]?")
    lead_rows = [i for i in rows if lead_re.fullmatch(info[i][0][0]["text"]) and len(info[i][0]) >= 2]
    lead_ok = len(lead_rows) >= max(
        1, -(-n * 6 // 10)
    )  # most rows start with a small number (a row may have lost it to OCR)
    lead_vals = [int(re.sub(r"\D", "", info[i][0][0]["text"])) for i in lead_rows]
    seq = lead_ok and lead_vals == sorted(lead_vals)
    id_ws = {i: info[i][0][0] for i in lead_rows} if (lead_ok and seq) else {}
    qty_lead = {i: info[i][0][0] for i in lead_rows} if (lead_ok and not seq) else {}
    # 3. cluster the numbers at the end of the rows into columns
    gap = 0.012 * width
    toks = sorted(((i, w) for i in rows for w in info[i][1]), key=lambda t: (t[1]["x0"] + t[1]["x1"]) / 2)
    cols: list[dict] = []
    for i, w in toks:
        for c in cols:
            if w["x0"] <= c["x1"] + gap and w["x1"] >= c["x0"] - gap and all(i != r for r, _ in c["t"]):
                c["x0"], c["x1"] = min(c["x0"], w["x0"]), max(c["x1"], w["x1"])
                c["t"].append((i, w))
                break
        else:
            cols.append({"x0": w["x0"], "x1": w["x1"], "t": [(i, w)]})
    need = 1 if n == 1 else -(-n * 5 // 10)
    keep = sorted((c for c in cols if len(c["t"]) >= need), key=lambda c: c["x0"])
    if not keep:
        return [], -1, {}
    dropped = {id(w) for c in cols if c not in keep for _, w in c["t"]}
    for c in keep:
        c["v"] = {i: w for i, w in c["t"]}
        c["pct"] = sum(bool(_PCT.match(w["text"])) for _, w in c["t"]) >= 0.5 * len(c["t"])
    # 4. roles: qty x unit price = amount, found by arithmetic
    numeric = lambda c: sum(_val(w["text"]) is not None for _, w in c["t"]) >= 0.5 * len(c["t"])
    money_cols = [k for k, c in enumerate(keep) if not c["pct"] and numeric(c)]
    role: dict[int, str] = {}
    best, bscore = None, (0,)
    for q in money_cols:
        for p in money_cols:
            for a in money_cols:
                if len({q, p, a}) < 3:
                    continue
                sat = 0
                for i in rows:
                    vq, vp, va = (_val(keep[k]["v"][i]["text"]) if i in keep[k]["v"] else None for k in (q, p, a))
                    if None not in (vq, vp, va) and abs(vq * vp - va) <= max(0.011, 0.006 * abs(va)):
                        sat += 1
                sc = (sat, q < p < a, a)
                if sat >= (n if n <= 2 else -(-n * 6 // 10)) and sc > bscore:
                    best, bscore = (q, p, a), sc
    if best:
        role[best[0]], role[best[1]], role[best[2]] = "qty", "unit_price", "line"
    elif money_cols:
        role[money_cols[-1]] = "line"
        if len(money_cols) >= 2:
            role[money_cols[-2]] = "unit_price"
        if len(money_cols) >= 3:
            role[money_cols[-3]] = "qty"
    last_money = money_cols[-1] if money_cols else None
    amount_k = last_money if last_money is not None else None
    # 5. names for the other columns come from the header lines just above the first row (when they were read)
    pitch = median(blk["gaps"]) if blk.get("gaps") else 3.0 * h
    hdr, j = [], rows[0] - 1
    while (
        j >= max(0, rows[0] - 3)
        and (not hdr or lines[j + 1]["cy"] - lines[j]["cy"] <= max(1.9 * h, 0.7 * pitch))
        and (hdr or lines[rows[0]]["cy"] - lines[j]["cy"] <= max(3.2 * h, 1.4 * pitch))
    ):
        hdr += lines[j]["words"]
        j -= 1
    heads: dict[int, list[dict]] = {k: [] for k in range(len(keep))}
    for w in hdr:
        cx = (w["x0"] + w["x1"]) / 2
        k, d = min(((k, abs(cx - (c["x0"] + c["x1"]) / 2)) for k, c in enumerate(keep)), key=lambda t: t[1])
        if d <= 0.07 * width:
            heads[k].append(w)
    keys: dict[int, str] = {}
    for k in range(len(keep)):
        txt = " ".join(w["text"] for w in sorted(heads[k], key=lambda w: (round(w["y0"] / h), w["x0"])))
        keys[k] = re.sub(r"[^a-z0-9]+", "_", re.sub(r"\(.*?\)", "", txt.lower())).strip("_") or f"col_{k + 1}"
    names: dict[int, str] = {}
    for k in range(len(keep)):
        r = role.get(k)
        names[k] = (
            "qty" if r == "qty" else "unit_price" if r == "unit_price" else "amount" if k == amount_k else keys[k]
        )
    used = set()
    for k in names:
        while names[k] in used:
            names[k] += "_2"
        used.add(names[k])
    # 6. build the items
    items = []
    first_col_x = keep[0]["x0"]
    for i in rows:
        head = info[i][0]
        cells = {}
        for k, c in enumerate(keep):
            cells[names[k]] = c["v"][i]["text"] if i in c["v"] else ""
        desc_ws = [w for w in head if w is not id_ws.get(i) and w is not qty_lead.get(i)] + [
            w for _, w in toks if _ == i and id(w) in dropped and w["x1"] <= first_col_x
        ]
        extra = [lines[j] for j in blk.get("wraps", {}).get(i, [])]
        desc = " ".join(w["text"] for w in sorted(desc_ws, key=lambda w: w["x0"])) + "".join(
            " " + ln["text"] for ln in extra
        )
        it = {"id": id_ws[i]["text"] if i in id_ws else "", "description": desc.strip()}
        it["qty"] = cells.pop("qty", qty_lead[i]["text"] if i in qty_lead else "")
        it["unit_price"] = cells.pop("unit_price", "")
        it["amount"] = cells.pop("amount", "")
        it.update(cells)
        allw = (
            list(head)
            + [w for c in keep for ww in [c["v"].get(i)] if ww for w in [ww]]
            + [w for ln in extra for w in ln["words"]]
        )
        it.update({"bbox": _box(allw), "page": page, "_cy": lines[i]["cy"]})
        items.append(it)
    labels = [{"key": k, "label": k.replace("_", " ").title(), "cat": "other"} for k in [*names.values()]]
    for k, lab in (("description", "Description"), ("qty", "Qty"), ("unit_price", "Unit price"), ("amount", "Amount")):
        if not any(x["key"] == k for x in labels):
            labels.append({"key": k, "label": lab})
    return items, blk["last"], {"columns": labels, "footer": {}, "footer_bbox": [], "method": "data"}


def _defects(items: list[dict]) -> int:
    """Signs of a row-by-row misreading: a row without a description, a figure of another column inside the description, an amount without its quantity or unit price."""
    n = 0
    for it in items:
        d = str(it.get("description", "") or "")
        n += (
            (not d.strip())
            + bool(re.search(r"\d{3,}|%", d))
            + bool(it.get("amount") and not (it.get("qty") and it.get("unit_price")))
        )
    return n


def extract_line_items(words: list[dict], width: float, height: float, page: int = 1) -> tuple[list[dict], int, dict]:
    """Line items from two independent readers: the header-driven one and the data-driven one (see above). The result with the
    better internal consistency wins (every row has an amount, qty x price = amount, no amount stuck in a description).
    """

    def repaired(
        r: tuple,
    ) -> tuple:  # what the arithmetic of a row can restore is restored BEFORE the readers are compared
        items, last, meta = r
        reps = _repair_rows(items) if items else []
        return items, last, ({**meta, "repairs": reps} if reps else meta)

    old = repaired(_extract_by_header(words, width, height, page))
    got: dict[str, tuple] = {}
    for name, reader in (("data", _extract_by_data), ("columns", _extract_by_columns)):
        try:
            got[name] = repaired(reader(words, width, height, page))
        except Exception as exc:  # a bad reading must never break the extraction
            logging.getLogger("documind").debug("Line-item reader %s failed: %s", name, exc)
    key = lambda r: (_score_items(r[0]), -_defects(r[0]), len(r[0]))
    best = old
    for r in got.values():
        if key(r) > key(best):
            best = r
    cols = got.get("columns")
    nums = lambda r: [(it.get("qty"), it.get("unit_price"), it.get("amount")) for it in r[0]]
    if cols is not None and best is old and cols[0] and nums(cols) == nums(old):
        best = cols  # the two readers agree on every number: the column reader attaches the wrapped lines of a description to the right row
    if best[0] and all(
        _totals_lead({"words": [{"text": t} for t in str(it.get("description", "")).split()[:2]]}) for it in best[0]
    ):
        return (
            [],
            -1,
            {},
        )  # a "table" whose rows are all Subtotal / Tax / Total lines is the totals block: no goods, and the totals must be searched from the top
    return best


def _check_items(items: list[dict], subtotal: float | None, total: float | None = None) -> dict:
    """Repair amounts that OCR damaged, using qty x unit price, and compare the sum with the printed Subtotal.
    No repair when the table has tax / discount columns: there amount != qty x price is normal; the rows are then
    checked on the taxable-value column (against the subtotal) or on the amounts (against the grand total)."""
    if any(re.search(r"tax|gst|vat|tva|disc|remise", k) for it in items for k in it):
        for it in items:
            it["corrected"] = False
        sm = lambda k: [parse_amount(i[k]) if i.get(k) else None for i in items]
        amt = sm("amount")
        s_amt = round(sum(v for v in amt if v is not None), 2)
        tv = sm("taxable_value") if any("taxable_value" in i for i in items) else None
        if tv is not None and subtotal is not None and None not in tv:
            ok = abs(sum(tv) - subtotal) <= 0.01
        elif amt and None not in amt and (subtotal is not None or total is not None):
            ok = any(v is not None and abs(s_amt - v) <= 0.01 for v in (subtotal, total))  # amounts before or after tax
        else:
            ok = None
        return {"items_sum": s_amt, "matches_subtotal": ok}

    def val(s):
        return parse_amount(s) if s else None

    calc = []
    for it in items:
        q, u = val(it["qty"]), val(it["unit_price"])
        calc.append(round(q * u, 2) if q is not None and u is not None else None)
    raw = [val(it["amount"]) for it in items]
    fixed = [False] * len(items)

    def total(vs):
        return round(sum(v for v in vs if v is not None), 2)

    use_calc = [c if c is not None else r for c, r in zip(calc, raw)]
    if subtotal is not None:
        if abs(total(raw) - subtotal) > 0.01 and abs(total(use_calc) - subtotal) <= 0.01:
            for i, (c, r) in enumerate(zip(calc, raw)):
                if c is not None and (r is None or abs(c - r) > 0.01):
                    items[i]["amount"], fixed[i] = _fmt(c), True
    else:
        for i, (c, r) in enumerate(zip(calc, raw)):
            if c is not None and (r is None or r == 0):
                items[i]["amount"], fixed[i] = _fmt(c), True
    for it, f in zip(items, fixed):
        it["corrected"] = f
    s = total([val(it["amount"]) for it in items])
    return {"items_sum": s, "matches_subtotal": None if subtotal is None else abs(s - subtotal) <= 0.01}


# --------------------------------------------------------------------------- totals and key: value pairs
def _key_of(text: str) -> str | None:
    """Label of an amount line, in English or French (accents are optional: the OCR often drops them)."""
    t = text.lower()
    if re.search(r"sub[\s_-]?total\b|\bsous[\s_-]?total\b|\b(total|montant)\s+h\.?t\b|\bh\.?t\s*:", t):
        return "SUB_TOTAL"
    if re.search(
        r"\b(amount|balance)\s+due\b|\bdue\s+amount\b|\bbalance\b|\bnet\s+[àa]\s+payer\b|\breste\s+[àa]\s+payer\b|\bsolde\b|\bmontant\s+d[ûu]\b",
        t,
    ):
        return "AMOUNT_DUE"
    if re.search(r"\bdiscount\b|\bremise\b|\brabais\b|\br[ée]duction\b", t):
        return "DISCOUNT"
    has_tax = re.search(r"\b(tax|taxe|taxes|vat|gst|tva|igst|cgst|sgst)\b", t)
    if (
        re.search(r"\b(total|montant)\b", t)
        and not re.search(r"\b(qty|quantity|words|quantit[ée]|qt[ée]|lettres)\b", t)
        and (not has_tax or re.search(r"incl|including|inclus", t))
    ):
        return "TOTAL"
    if has_tax:
        return "TAX"
    return None


_TRIGGER = re.compile(
    r"^(sub[_-]?total|subtotal|sous[_-]?total|total|tax|taxe|tax:vat|vat|gst|tva|igst|cgst|sgst|discount|remise|rabais|balance|solde|reste|amount|montant|grand|net|shipping)\b",
    re.I,
)
_GLUE = {"grand", "sub", "sous", "balance", "amount", "montant", "net", "reste", "total"}


def _segments(words: list[dict]) -> list[list[dict]]:
    """Split a row where several keys sit side by side ("SUB_TOTAL : 176.20   TAX:VAT (4.2%): 41.55")."""
    segs: list[list[dict]] = []
    for i, w in enumerate(words):
        prev = re.sub(r"[^a-z]", "", words[i - 1]["text"].lower()) if i else ""
        if _TRIGGER.match(w["text"]) and not (segs and prev in _GLUE and len(segs[-1]) == 1):
            segs.append([w])
        elif segs:
            segs[-1].append(w)
    return segs


def extract_totals(lines: list[dict], start: int = 0, page: int = 1) -> dict[str, dict]:
    found: dict[str, list[tuple[float, dict]]] = {}
    for ln in lines[start:]:
        for seg in _segments(ln["words"]):
            key = _key_of(" ".join(w["text"] for w in seg))
            if not key:
                continue
            toks = [w for w in seg if _money(w["text"])] or [w for w in seg if _num(w["text"])][-1:]
            if not toks:
                continue
            w = max(toks, key=lambda w: w["x1"])
            v = parse_amount(w["text"])
            if v is not None:
                found.setdefault(key, []).append(
                    (v, {"text": w["text"].strip("()"), "bbox": _box([w]), "page": page, "cy": (w["y0"] + w["y1"]) / 2})
                )
    pick = {
        "SUB_TOTAL": lambda c: c[0],
        "TAX": lambda c: c[0],
        "DISCOUNT": lambda c: c[0],
        "AMOUNT_DUE": lambda c: c[-1],
        "TOTAL": lambda c: max(c, key=lambda x: x[0]),
    }
    out = {k: pick[k](c)[1] | {"value": pick[k](c)[0]} for k, c in found.items()}
    if (
        len(found.get("TAX", [])) > 1 and "SUB_TOTAL" in out and "TOTAL" in out
    ):  # "Sales Tax 6%" + "Tax 2%" -> both count
        lo, hi = out["SUB_TOTAL"]["cy"] - 2, out["TOTAL"]["cy"] + 2
        grp = [x for x in found["TAX"] if lo <= x[1]["cy"] <= hi]
        if len(grp) > 1:
            tot = round(sum(v for v, _ in grp), 2)
            bb = [i["bbox"] for _, i in grp]
            out["TAX"] = {
                "text": _fmt(tot),
                "value": tot,
                "page": page,
                "cy": grp[0][1]["cy"],
                "bbox": [min(b[0] for b in bb), min(b[1] for b in bb), max(b[2] for b in bb), max(b[3] for b in bb)],
            }
    return out


_KV = {
    "DUE_DATE": (
        re.compile(
            r"\bdue\s*date\b|\bpayment\s+due\b|\bdate\s+due\b|\bdate\s+d.?[ée]ch[ée]ance\b|\b[ée]ch[ée]ance\b|\bdate\s+limite\b|\bpayable\s+le\b"
        ),
        "date",
    ),
    "DATE": (
        re.compile(
            r"(?<!due )(?<!ch[ée]ance )\b(?:date\s+(?:de\s+(?:la\s+)?(?:facture|facturation)|d.?[ée]mission)|[ée]mise?\s+le|(?:invoice\s+|issue\s+|issued\s+|billing\s+)?date)\b(?!\s+(?:due|d.?[ée]ch[ée]ance|limite))"
        ),
        "date",
    ),
    "NUMBER": (
        re.compile(
            r"\binv(?:oice)?\s*(?:#|no\.?|number|num\.?|id\b)|\bfacture\s*(?:#|n[°ºo]\.?|num[ée]ro|num\.?)|\bn[°º]\s*(?:de\s+)?facture\b|\bnum[ée]ro\s+de\s+facture\b"
        ),
        "id",
    ),
    "PO_NUMBER": (
        re.compile(
            r"\bp\.?o\.?\s*(?:#|no\.?|number)?(?![a-z])|\bpurchase\s+order\b|\bbon\s+de\s+commande\b|\bn[°º]\s*(?:de\s+)?commande\b"
        ),
        "id",
    ),
}


def extract_pairs(lines: list[dict], page: int = 1) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for idx, ln in enumerate(lines):
        text, pos, offs = ln["text"], 0, []
        for w in ln["words"]:
            offs.append(pos)
            pos += len(w["text"]) + 1
        low = text.lower()
        for label, (rx, kind) in _KV.items():
            if label in out:
                continue
            m = rx.search(low)
            if not m:
                continue

            def good(w):
                return (
                    bool(DATE_RE.match(w["text"]))
                    if kind == "date"
                    else (any(c.isdigit() for c in w["text"]) and len(w["text"]) >= 2 and not DATE_RE.match(w["text"]))
                )

            if (
                kind == "date"
            ):  # "Date: 1 decembre 2005", "Due date: December 1st, 2026": several words, month in letters
                f = next((f for f in find_dates(text[m.end() :]) if f.start <= 3), None)
                if f:
                    a_, b_ = m.end() + f.start, m.end() + f.end
                    ws = [w for w, o in zip(ln["words"], offs) if o < b_ and o + len(w["text"]) > a_]
                    if ws:
                        out[label] = {"text": text[a_:b_], "bbox": _box(ws), "page": page}
                        continue
            same = [w for w, o in zip(ln["words"], offs) if o >= m.end() and re.search(r"\w", w["text"])]
            if same:  # value right after the key, same row
                if good(same[0]):
                    out[label] = {"text": same[0]["text"].lstrip(":#"), "bbox": _box([same[0]]), "page": page}
                continue
            key_x1 = max(w["x1"] for w, o in zip(ln["words"], offs) if o < m.end())
            for nb in (
                lines[idx + 1] if idx + 1 < len(lines) else None,
                lines[idx - 1] if idx else None,
            ):  # OCR split the row in two
                if nb and abs(nb["cy"] - ln["cy"]) <= 1.6 * max(1.0, ln["y1"] - ln["y0"]):
                    if kind == "date":  # the date on the neighbouring row, month in letters
                        nbw = [w for w in nb["words"] if w["x0"] >= key_x1 - 2]
                        nt = " ".join(w["text"] for w in nbw)
                        f = next(iter(find_dates(nt)), None)
                        if f:
                            pos, ws = 0, []
                            for w in nbw:
                                if pos < f.end and pos + len(w["text"]) > f.start:
                                    ws.append(w)
                                pos += len(w["text"]) + 1
                            if ws:
                                out[label] = {"text": nt[f.start : f.end], "bbox": _box(ws), "page": page}
                                break
                    cand = [w for w in nb["words"] if w["x0"] >= key_x1 - 2 and good(w)]
                    if cand:
                        out[label] = {"text": cand[0]["text"].lstrip(":#"), "bbox": _box([cand[0]]), "page": page}
                        break
    return out


# --------------------------------------------------------------------------- glue
def _has(label: str, fields: list[dict]) -> bool:
    texts = [f["text"] for f in fields if f["label"] == label]
    if label in ("SUB_TOTAL", "TAX", "TOTAL", "DISCOUNT", "AMOUNT_DUE"):
        return any(_money(t) or (_num(t) and "." in t) for tx in texts for t in tx.split())
    if label in ("DATE", "DUE_DATE"):
        return any(DATE_RE.match(t.strip(":")) for tx in texts for t in tx.split()) or any(
            find_dates(tx) for tx in texts
        )
    return any(any(c.isdigit() for c in t) for tx in texts for t in tx.split())


def _consistent(t: dict) -> bool:
    if "SUB_TOTAL" not in t or "TOTAL" not in t:
        return False
    v = lambda k: t[k]["value"] if k in t else 0.0
    return abs(v("SUB_TOTAL") + v("TAX") - v("DISCOUNT") - t["TOTAL"]["value"]) <= 0.01


def _reconcile(readings: list[dict]) -> dict:
    """Merge the totals of several OCR readings. When their numbers disagree, keep the combination where
    subtotal + tax - discount = total (an OCR slip such as 14.76 -> 1476 cannot satisfy it)."""
    keys = sorted({k for r in readings for k in r})
    cands = {k: [] for k in keys}
    for r in readings:
        for k in keys:
            if k in r and all(abs(r[k]["value"] - c["value"]) > 1e-9 for c in cands[k]):
                cands[k].append(r[k])
    merged = {k: cands[k][0] for k in keys}
    if _consistent(merged) or not all(k in cands for k in ("SUB_TOTAL", "TOTAL")):
        return merged
    for combo in itertools.product(*(cands[k] for k in keys)):
        t = dict(zip(keys, combo))
        if _consistent(t):
            return t
    return merged


def _from_footer(meta: dict, page: int) -> dict[str, dict]:
    """SUB_TOTAL / TAX / TOTAL from the "Total" row printed inside the table (taxable value, tax amounts, total)."""
    f, bb = meta.get("footer") or {}, meta.get("footer_bbox") or [0, 0, 0, 0]
    cats = {c["key"]: c.get("cat") for c in meta.get("columns", [])}
    out: dict[str, dict] = {}

    def put(label, v):
        out[label] = {"text": _fmt(v), "value": round(v, 2), "bbox": bb, "page": page}

    val = lambda k: parse_amount(f[k]) if k in f else None
    if val("amount") is not None:
        put("TOTAL", val("amount"))
    if val("taxable_value") is not None:
        put("SUB_TOTAL", val("taxable_value"))
    tax = [val(k) for k in f if cats.get(k) in ("taxamt", "tax") and val(k) is not None]
    if tax:
        put("TAX", sum(tax))
    return out


def _totals_from_rows(items: list[dict], totals: dict, page: int) -> None:
    """When the totals block could not be read (or gives a total that is smaller than a single row, which cannot be), and every row of the table adds up,
    the totals are what the rows say: sum of the taxable values (or of qty x price), sum of the tax amounts, sum of the amounts. They are marked
    "computed" so the screen shows they were not read. A total that is plausible is never replaced."""
    rows = []
    for it in items:
        a, q, p = _val(str(it.get("amount", ""))), _val(str(it.get("qty", ""))), _val(str(it.get("unit_price", "")))
        if None in (a, q, p) or not _row_consistent(it, a, q, p):
            return
        taxes = [
            v
            for k, x in it.items()
            if re.search(r"tax(?!able)|vat|gst|tva", k)
            and not re.search(r"rate|pct", k)
            and "%" not in str(x)
            and (v := _val(str(x))) is not None
        ]
        t = _val(str(it.get("taxable_value", ""))) if it.get("taxable_value") not in (None, "") else q * p
        rows.append((a, t, sum(taxes)))
    if not rows:
        return
    put = lambda label, v: totals.__setitem__(
        label, {"text": _fmt(v), "value": round(v, 2), "bbox": [0, 0, 0, 0], "page": page, "computed": True}
    )
    amount = round(sum(r[0] for r in rows), 2)
    if not any(
        r[2] for r in rows
    ):  # amounts WITHOUT the tax of the row (tax is added below the table): the rows say the subtotal, not the total
        if "SUB_TOTAL" not in totals:
            put("SUB_TOTAL", amount)
        return
    cur = totals.get("TOTAL", {}).get("value")
    if cur is not None and cur >= max(r[0] for r in rows) - 0.01:
        return
    put("TOTAL", amount)
    if "SUB_TOTAL" not in totals:
        put("SUB_TOTAL", round(sum(r[1] for r in rows), 2))
    if "TAX" not in totals and any(r[2] for r in rows):
        put("TAX", round(sum(r[2] for r in rows), 2))


def _row_ok(it: dict) -> bool:
    a, q, p = _val(str(it.get("amount", ""))), _val(str(it.get("qty", ""))), _val(str(it.get("unit_price", "")))
    return None not in (a, q, p) and bool(q) and _row_consistent(it, a, q, p)


def _vote_cells(items: list[dict], candidates: list[list[dict]]) -> list[str]:
    """The same small page read several times (sizes / cleanups) makes different digit mistakes. For every cell of the chosen table the value that
    most of the readings give wins (at least two, and more than the chosen one). Only readings with the same number of rows take part. -> what changed.
    A vote never breaks a row whose arithmetic already works: when the other readings have their columns shifted (a unit price in the quantity cell) they can
    agree with each other on wrong values, and a row that adds up (1 x 25 000 + 5 000 = 30 000) is the best evidence that the chosen reading is right.
    """
    same = [c for c in candidates if len(c) == len(items) and c and c is not items]
    if len(same) < 2:
        return []
    out: list[str] = []
    for i, it in enumerate(items):
        for k in ("qty", "unit_price", "amount", "taxable_value"):
            vals = [it.get(k)] + [c[i].get(k) for c in same]
            nums = [_val(str(v)) if v not in (None, "") else None for v in vals]
            cnt: dict[float, int] = {}
            for v in nums:
                if v is not None:
                    cnt[v] = cnt.get(v, 0) + 1
            if not cnt:
                continue
            top = max(cnt, key=lambda v: cnt[v])
            if nums[0] != top and cnt[top] >= 2 and cnt[top] > cnt.get(nums[0], 0):
                txt = next(str(v) for v, nv in zip(vals, nums) if nv == top)
                was, before = it.get(k), _row_ok(it)
                it[k] = txt
                if before and not _row_ok(it):
                    it[k] = was  # the row added up, and no longer does with the voted value: keep what was read
                    continue
                out.append(f"row {i + 1}: {k} {was} -> {txt} (most readings agree)")
    return out


def has_consistent_row(items: list[dict]) -> bool:
    """At least one row whose quantity x unit price (+ taxes) gives its amount: the evidence that the table was really read (noise does not add up)."""
    for it in items:
        a, q, p = _val(str(it.get("amount", ""))), _val(str(it.get("qty", ""))), _val(str(it.get("unit_price", "")))
        if None not in (a, q, p) and q and _row_consistent(it, a, q, p):
            return True
    return False


def apply_rules(
    words: list[dict],
    fields: list[dict],
    width: float,
    height: float,
    page: int = 1,
    alt_words: list[dict] | None = None,
    alt_readings: list[list[dict]] | None = None,
) -> dict:
    """-> {"fields": merged fields, "items": [...], "items_check": {...}}.
    `alt_words` / `alt_readings` = other OCR readings of the same page (different modes / zoom): the OCR is fragile on
    tables, so every reading is tried and the one whose items add up to the printed subtotal wins."""
    readings = [words] + list(alt_readings or []) + ([alt_words] if alt_words else [])
    per = []
    for rw in readings:
        ls = _lines(rw)
        its, end, meta = extract_line_items(rw, width, height, page)
        per.append(
            (its, extract_totals(ls, start=end + 1 if end >= 0 else 0, page=page), extract_pairs(ls, page), meta)
        )
    totals = _reconcile([r[1] for r in per])
    pairs: dict[str, dict] = {}
    for r in per:
        pairs = {**r[2], **pairs}
    sub = totals.get("SUB_TOTAL", {}).get("value")
    items, meta, best = [], {}, None
    for (
        r
    ) in (
        per
    ):  # the best table wins: rows that are consistent (qty x price = amount), plus a bonus when they add up to the printed subtotal
        cand = copy.deepcopy(r[0])
        if not cand:
            continue
        score = _score_items(cand) + (3.0 if _check_items(copy.deepcopy(cand), sub).get("matches_subtotal") else 0.0)
        if best is None or score > best + 1e-9:  # a tie keeps the earlier (cheaper) reading
            items, meta, best = cand, r[3], score
    if items and len(per) > 2:
        votes = _vote_cells(items, [r[0] for r in per])
        if votes:
            votes += _repair_rows(items)  # the amounts follow the voted quantity and unit price
            meta = {**meta, "repairs": list(dict.fromkeys(list(meta.get("repairs", [])) + votes))}
    if "TAX" in totals and "SUB_TOTAL" in totals and "TOTAL" in totals and not _consistent(totals):
        gap = round(
            totals["TOTAL"]["value"]
            - totals["SUB_TOTAL"]["value"]
            + (totals["DISCOUNT"]["value"] if "DISCOUNT" in totals else 0),
            2,
        )
        if gap > 0:  # a tax line was read, but its digits are damaged: use total - subtotal
            totals["TAX"] = {**totals["TAX"], "text": _fmt(gap), "value": gap, "computed": True}
    foot = _from_footer(meta, page)
    for k, v in foot.items():  # "Total" row inside the table (GST invoices)
        totals.setdefault(k, v)
    amounts = [parse_amount(i["amount"]) for i in items if i.get("amount")]
    if items and amounts and None not in amounts:
        s_amt = round(sum(amounts), 2)
        for c in [r[1]["TOTAL"] for r in per if "TOTAL" in r[1]] + ([foot["TOTAL"]] if "TOTAL" in foot else []):
            if abs(c["value"] - s_amt) <= 0.01:
                totals["TOTAL"] = c
                break
    _totals_from_rows(items, totals, page)
    sub = totals.get("SUB_TOTAL", {}).get("value")
    check = {**_check_items(items, sub, totals.get("TOTAL", {}).get("value")), **meta} if items else {}
    force: dict[str, dict] = {}
    if all(k in foot for k in ("SUB_TOTAL", "TAX", "TOTAL")) and _consistent(
        foot
    ):  # the Total row of the table adds up ...
        cur = {
            lab: {"value": v}
            for lab in ("SUB_TOTAL", "TAX", "TOTAL", "DISCOUNT")
            for f in fields
            if f["label"] == lab and (v := parse_amount(f["text"])) is not None
        }
        if not _consistent(
            cur
        ):  # ... and the fields of the detector do not: the table is right (a box on one of two tax columns reads 900 for 1800)
            force = {
                lab: foot[lab]
                for lab in ("SUB_TOTAL", "TAX", "TOTAL")
                if lab in cur and abs(cur[lab]["value"] - foot[lab]["value"]) > 0.01
            }
    new = []
    for label, r in {**pairs, **totals, **force}.items():
        if not _has(label, fields) or label in force:
            from .confidence import evidence_confidence, words_in_box

            comp = bool(r.get("computed"))
            new.append(
                {
                    "label": label,
                    "text": r["text"],
                    "confidence": evidence_confidence(
                        None if comp else (words_in_box(words, r["bbox"]) if words and r.get("bbox") else None),
                        r.get("value") is not None,
                        labelled=True,
                        computed=comp,
                    ),
                    "bbox": r["bbox"],
                    "page": page,
                    "source": "computed" if r.get("computed") else "rule",
                }
            )
    replaced = {f["label"] for f in new}
    merged = [f for f in fields if f["label"] not in replaced] + new
    for it in items:
        it.pop("_cy", None)
    foot_amt = parse_amount(meta["footer"]["amount"]) if meta.get("footer", {}).get("amount") else None
    s_items = [parse_amount(i["amount"]) for i in items if i.get("amount")]
    foot_ok = foot_amt is not None and s_items and None not in s_items and abs(sum(s_items) - foot_amt) <= 0.01
    bad_rows = any(
        None not in (a, q, u) and not _row_consistent(it, a, q, u)
        for it in items
        for a, q, u in [
            (_val(str(it.get("amount", ""))), _val(str(it.get("qty", ""))), _val(str(it.get("unit_price", ""))))
        ]
    )
    return {
        "fields": merged,
        "items": items,
        "items_check": check,
        # adding up to the printed subtotal is not enough: a single wrong row can equal it by chance (a misread table of one row), so the rows must also be consistent
        "confident": bool(items) and (check.get("matches_subtotal") is True or bool(foot_ok)) and not bad_rows,
        "table_seen": any(r[3].get("columns") for r in per),
    }


def items_to_text(items: list[dict]) -> str:
    out = []
    for it in items:
        s = (f"{it['qty']} x " if it["qty"] else "") + it["description"]
        if it["unit_price"]:
            s += f" @ {it['unit_price']}"
        if it["amount"]:
            s += f" = {it['amount']}"
        out.append(s)
    return " ; ".join(out)
