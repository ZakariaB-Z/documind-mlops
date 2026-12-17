"""The result of a reading as a PDF report (next to the CSV).

    results_to_pdf(results, names)  -> bytes        one report: a summary, then one section per document
    result_to_pdf(result, name)     -> bytes        the same for ONE document

A section holds: the file, its type and confidence, the warnings, the fields, the line items (invoices, receipts), the check of the
calculations (quantity x unit price = amount, the totals) and the cross-checks. The layout is written in HTML and drawn by PyMuPDF
(already in requirements.txt: no new package). Letters with accents and right-to-left text (Arabic) are drawn too.
"""

from __future__ import annotations

import io
import time
from html import escape

try:  # PyMuPDF >= 1.24.3 is imported as `pymupdf`; older ones as `fitz`
    import pymupdf as _mu
except ImportError:  # pragma: no cover
    import fitz as _mu

from .calc_verify import verify_calculations

TYPE_LABEL = {"invoice": "Invoice", "receipt": "Receipt", "cheque": "Cheque", "contract": "Contract"}
MAX_ITEM_COLUMNS = 8  # an A4 page holds about this many readable columns

CSS = """
body { font-family: sans-serif; font-size: 9.5pt; color: #14150f; }
h1 { font-size: 20pt; margin: 0 0 2pt 0; }
h2 { font-size: 14pt; margin: 0 0 2pt 0; }
h3 { font-size: 10.5pt; margin: 12pt 0 4pt 0; color: #5a5d3f; }
p.meta { color: #6b6e55; margin: 0 0 6pt 0; }
table { width: 100%; border-collapse: collapse; }
th { text-align: left; padding: 3pt 4pt; font-size: 8.5pt; color: #5a5d3f; border-bottom: 1.2pt solid #8a8c78; }
td { padding: 3pt 4pt; border-bottom: 0.5pt solid #d8d6c9; vertical-align: top; }
td.r, th.r { text-align: right; }
td.dim { color: #8a8c78; }
p.warn { border-left: 3pt solid #d9b92e; padding: 2pt 0 2pt 6pt; margin: 3pt 0; }
p.bad  { border-left: 3pt solid #c2482f; padding: 2pt 0 2pt 6pt; margin: 3pt 0; color: #7a2f20; }
p.good { border-left: 3pt solid #8fbf2a; padding: 2pt 0 2pt 6pt; margin: 3pt 0; }
td.ok { color: #3a7d1e; } td.ko { color: #b3321b; } td.na { color: #8a8c78; }
tr.bad td { color: #b3321b; }
div.cover { margin-bottom: 10pt; }
"""


def _pct(x) -> str:
    try:
        return f"{100 * float(x):.0f} %"
    except (TypeError, ValueError):
        return ""


def _average_confidence(r: dict) -> float | None:
    cs = [f.get("confidence") for f in r.get("fields", []) if isinstance(f.get("confidence"), (int, float))]
    return sum(cs) / len(cs) if cs else None


def _nice(label: str) -> str:
    """A column label as the header gave it ("Unit price") or, when it is only a key, made readable ("unit_price" -> "Unit price")."""
    label = str(label)
    return label[:1].upper() + label[1:].replace("_", " ") if label == label.lower() or "_" in label else label


def _table(head: list[tuple[str, bool]], rows: list[list[str]], row_classes: list[str] | None = None) -> str:
    th = "".join(f'<th class="{"r" if right else ""}">{escape(h)}</th>' for h, right in head)
    body = []
    for i, row in enumerate(rows):
        cls = f' class="{row_classes[i]}"' if row_classes and row_classes[i] else ""
        tds = "".join(f'<td class="{"r" if head[j][1] else ""}">{c}</td>' for j, c in enumerate(row))
        body.append(f"<tr{cls}>{tds}</tr>")
    return f"<table><tr>{th}</tr>{''.join(body)}</table>"


def _items_section(r: dict) -> str:
    items = r.get("items") or []
    if not items:
        return ""
    cols = [c for c in (r.get("items_check") or {}).get("columns", []) if c.get("key")]
    keys = [
        (c["key"], _nice(c.get("label") or c["key"]))
        for c in cols
        if any(str(it.get(c["key"], "")).strip() for it in items)
    ]
    if not keys:
        keys = [
            (k, lab)
            for k, lab in (
                ("description", "Description"),
                ("qty", "Qty"),
                ("unit_price", "Unit price"),
                ("amount", "Amount"),
            )
            if any(it.get(k) for it in items)
        ]
    keys = keys[:MAX_ITEM_COLUMNS]
    numeric = lambda k: k != "description"
    head = [("#", False)] + [(lab, numeric(k)) for k, lab in keys]
    rows = [[str(i)] + [escape(str(it.get(k, "") or "")) for k, _ in keys] for i, it in enumerate(items, 1)]
    return "<h3>Line items</h3>" + _table(head, rows)


def _calc_section(r: dict) -> str:
    if not r.get("items"):
        return ""
    rep = verify_calculations(r)
    if rep["verdict"] == "unchecked":
        return ""
    sm = rep["summary"]
    if rep["verdict"] == "ok":
        banner = f'<p class="good">All the calculations match: {sm["rows_ok"] + sm["rows_wrong"]} row(s) recomputed (quantity x unit price), {sm["totals_ok"] + sm["totals_wrong"]} total(s) checked.</p>'
    else:
        n = sm["rows_wrong"] + sm["totals_wrong"]
        banner = f'<p class="bad">{n} calculation{"s do" if n != 1 else " does"} not match.</p>'
    out = ["<h3>Calculations</h3>", banner]
    if rep["totals"]:
        rows = [
            [
                escape(t["label"]),
                escape(t["formula"]),
                f'{t["computed"]:,.2f}{t["unit"]}' if t["computed"] is not None else "",
                f'{t["printed"]:,.2f}' if t["printed"] is not None else "",
                {"ok": "ok", "wrong": "wrong", "unchecked": "not checked"}[t["status"]],
            ]
            for t in rep["totals"]
        ]
        out.append(
            _table(
                [("Check", False), ("Formula", False), ("Recomputed", True), ("Printed", True), ("Result", False)],
                rows,
                ["bad" if t["status"] == "wrong" else "" for t in rep["totals"]],
            )
        )
    for m in rep["messages"]:
        out.append(f'<p class="bad">{escape(m)}</p>')
    return "".join(out)


def _checks_section(r: dict) -> str:
    """The cross-checks that ran (passed / failed); the ones that did not apply to this document are counted in one line."""
    checks = r.get("checks") or {}
    if not checks:
        return ""
    ran = {k: v for k, v in checks.items() if v is not None}
    skipped = len(checks) - len(ran)
    sign = {True: '<td class="ok">passed</td>', False: '<td class="ko">failed</td>'}
    rows = "".join(
        f"<tr><td>{escape(str(k).replace('_', ' '))}</td>{sign.get(v, '<td>' + escape(str(v)) + '</td>')}</tr>"
        for k, v in ran.items()
    )
    table = f"<table><tr><th>Check</th><th>Result</th></tr>{rows}</table>" if rows else ""
    note = (
        f'<p class="meta">{skipped} other check{"s" if skipped != 1 else ""} did not apply to this document.</p>'
        if skipped
        else ""
    )
    return f"<h3>Checks</h3>{table}{note}"


def _document_html(r: dict, name: str, first: bool) -> str:
    kind = r.get("doc_type") or "invoice"
    conf = _average_confidence(r)
    meta = " · ".join(
        x
        for x in (
            TYPE_LABEL.get(kind, kind),
            f"confidence {_pct(conf)}" if conf is not None else "",
            f"{r['n_pages']} page(s)" if r.get("n_pages") else "",
        )
        if x
    )
    parts = [
        f'<div style="{"" if first else "page-break-before: always;"}"><h2>{escape(name)}</h2><p class="meta">{escape(meta)}</p>'
    ]
    for w in r.get("warnings", []) or []:
        parts.append(f'<p class="warn">{escape(str(w.get("message", w)) if isinstance(w, dict) else str(w))}</p>')
    fields = r.get("fields") or []
    if fields:
        rows = [
            [escape(str(f.get("label", ""))), escape(str(f.get("text", ""))), _pct(f.get("confidence"))] for f in fields
        ]
        parts.append("<h3>Fields</h3>" + _table([("Field", False), ("Value", False), ("Confidence", True)], rows))
    parts += [_items_section(r), _calc_section(r), _checks_section(r), "</div>"]
    return "".join(parts)


def _render(html: str) -> bytes:
    story = _mu.Story(html=html, user_css=CSS)
    buf = io.BytesIO()
    writer = _mu.DocumentWriter(buf)
    page = _mu.paper_rect("a4")
    where = page + (40, 40, -40, -40)
    more = 1
    while more:
        dev = writer.begin_page(page)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue()


def results_to_pdf(
    results: list[dict], names: list[str] | None = None, *, title: str = "DocuMind extraction report"
) -> bytes:
    """One PDF for several results. `names` = the file name of each result (the first line of its section)."""
    names = list(names or [])
    names += [f"document {i}" for i in range(len(names) + 1, len(results) + 1)]
    kinds: dict[str, int] = {}
    for r in results:
        k = TYPE_LABEL.get(r.get("doc_type") or "invoice", r.get("doc_type") or "invoice")
        kinds[k] = kinds.get(k, 0) + 1
    warned = sum(1 for r in results if r.get("warnings"))
    summary = ", ".join(f"{n} {k.lower()}{'s' if n != 1 else ''}" for k, n in kinds.items()) or "no document"
    cover = (
        f'<div class="cover"><h1>{escape(title)}</h1><p class="meta">{escape(time.strftime("%d %b %Y, %H:%M"))} · {len(results)} document{"s" if len(results) != 1 else ""} '
        f"({escape(summary)}) · {warned} with warnings</p></div>"
    )
    body = "".join(_document_html(r, n, first=(i == 0)) for i, (r, n) in enumerate(zip(results, names)))
    return _render(f"<html><body>{cover}{body}</body></html>")


def result_to_pdf(result: dict, name: str = "document") -> bytes:
    return results_to_pdf([result], [name], title=name)
