"""Download as CSV or PDF on the 'Read documents' page (Streamlit AppTest, no database, no model).   pytest -q tests/integration/test_download_formats.py"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).with_name("_download_app.py"))


def labels(at) -> list[str]:
    return [b.proto.label for b in at.get("download_button")]


@pytest.fixture()
def at():
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def test_csv_is_the_default_and_gives_one_file_per_type(at):
    assert at.radio(key="dl_format").value == "CSV" and at.radio(key="dl_format").options == ["CSV", "PDF"]
    got = labels(at)
    assert (
        any("invoices.csv" in x for x in got) and any("receipts.csv" in x for x in got) and any("zip" in x for x in got)
    )
    assert not any("report" in x.lower() and "PDF" in x for x in got)


def test_choosing_pdf_offers_one_report_instead_of_the_csv_files(at):
    at.radio(key="dl_format").set_value("PDF").run()
    assert not at.exception, [e.value for e in at.exception]
    got = labels(at)
    assert any("extraction report" in x and "2 documents" in x for x in got)
    assert not any(".csv" in x or "zip" in x for x in got)


def test_every_result_can_be_downloaded_as_a_pdf_too(at):
    assert any("this result (PDF)" in x for x in labels(at)) and any("this result (JSON)" in x for x in labels(at))


def test_going_back_to_csv_brings_the_csv_files_back(at):
    at.radio(key="dl_format").set_value("PDF").run()
    at.radio(key="dl_format").set_value("CSV").run()
    assert any("invoices.csv" in x for x in labels(at))
