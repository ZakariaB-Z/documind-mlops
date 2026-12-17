"""The 'Read documents' page with two results already in it (an invoice and a receipt), for tests/integration/test_download_formats.py.
No API, no database, no model: the results are seeded in the session and the page only draws them (the backend is never called).
"""

import io
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st
from PIL import Image

from documind.ui import views as V


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (60, 40), "white").save(buf, "PNG")
    return buf.getvalue()


def _result(name: str, doc_type: str, total: str) -> dict:
    field = {"label": "TOTAL", "text": total, "confidence": 0.93, "bbox": [2, 2, 30, 12], "page": 1}
    return {
        "file": name,
        "doc_type": doc_type,
        "fields": [field],
        "items": [],
        "warnings": [],
        "calculations": [],
        "row": {"file": name, "total": total},
        "columns": ["file", "total"],
    }


V.init_state()
if "seeded" not in st.session_state:
    st.session_state["seeded"] = True
    st.session_state["results"] = [
        {"name": n, "data": _png(), "result": _result(n, t, v), "forced": "auto"}
        for n, t, v in (("inv.png", "invoice", "120,00"), ("rec.png", "receipt", "35,50"))
    ]
V.inject_theme()
V.read_view(None)
