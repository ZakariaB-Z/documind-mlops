"""DocuMind - the Streamlit front end: sign in / create account, dashboard, read documents, review queue, history, profile.

    pip install -r requirements.txt
    streamlit run streamlit_app.py                    # opens http://localhost:8501

Drop invoices, receipts, cheques and loan contracts: the page finds the type (or you choose it), reads the fields, shows them on the picture, lists the
checks that failed and gives ONE CSV PER DOCUMENT TYPE (invoices.csv, receipts.csv, cheques.csv, contracts.csv: the types are never mixed).
Signed in, every reading is kept in your history; as a guest you can read but nothing is saved.
A document with a failed check or a low confidence also goes to the Review queue (sidebar) until you validate or reject it.

This page does no reading itself: every action (sign in, read, history, profile) goes to the FastAPI server, which owns the models and the PostgreSQL database.
Start it first in another terminal:   uvicorn documind.api.main:app --port 8000
The address is http://127.0.0.1:8000 by default (not "localhost": on Windows that waits ~2 s on every call): change it with DOCUMIND_API_URL, or in the "Connection" box of the sign-in page.
The pages are in documind/ui/views.py, the look in documind/ui/theme.py, the API client in documind/ui/backend.py.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
for _p in (str(ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)  # `import documind` works wherever streamlit is started from

import streamlit as st  # noqa: E402

_torch = sys.modules.get(
    "torch"
)  # Streamlit's file watcher walks every module's __path__ and torch.classes raises "Tried to instantiate class '__path__._path'" (harmless noise).
if (
    _torch is not None
):  # Only patched when torch is ALREADY loaded: importing it here would change the order in which the DLLs load
    try:  # (numpy / scikit-learn / torch each bring an OpenMP runtime: "OMP: Error #15" on Windows + Anaconda).
        _torch.classes.__path__ = []
    except Exception as exc:
        logging.getLogger("documind").debug("torch.classes.__path__ patch skipped: %s", exc)

st.set_page_config(page_title="DocuMind", page_icon="🧾", layout="wide", initial_sidebar_state="expanded")

from documind.ui import views as V  # noqa: E402

V.inject_theme()
V.init_state()

if not (V.signed_in() or st.session_state["guest"]):
    V.auth_view()
else:
    backend = V.current_backend()
    V.sidebar(backend)
    page = st.session_state["page"] if V.signed_in() else "read"
    V.guard(
        {
            "dashboard": V.dashboard_view,
            "read": V.read_view,
            "review": V.review_view,
            "history": V.history_view,
            "profile": V.profile_view,
        }[page],
        backend,
    )
