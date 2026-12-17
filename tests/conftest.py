"""Tests never download a pretrained OCR model or the handwriting recognizer (~1.3 GB) and never depend on one being installed.

The tests that touch accounts / history need a PostgreSQL server. Either
  * set DOCUMIND_TEST_DATABASE_URL (e.g. postgresql://documind:documind@localhost:5432/documind_test: an empty database that may be written to), or
  * `pip install pgserver`: a throw-away PostgreSQL is started for the test session, nothing to install or configure.
Every test gets its own schema, dropped afterwards, so the tests never see each other's rows and your real data is never touched.
"""

import os
import tempfile
import uuid

import pytest


@pytest.fixture(autouse=True)
def _no_pretrained_ocr_download(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCUMIND_PRETRAINED_OCR", "off")
    monkeypatch.setenv(
        "DOCUMIND_HANDWRITING", "off"
    )  # no handwriting recognizer (torch + 1.3 GB), and so no "handwriting_unavailable" warning in the results; the tests of
    # that recognizer (tests/unit/test_handwriting.py, test_date_reader.py) set the variable themselves
    monkeypatch.setenv("DOCUMIND_TELEMETRY_PATH", str(tmp_path / "monitoring" / "inference_telemetry.jsonl"))


@pytest.fixture(scope="session")
def postgres_url():
    url = os.getenv("DOCUMIND_TEST_DATABASE_URL")
    if url:
        yield url
        return
    try:
        import pgserver
    except ImportError:
        pytest.skip("no PostgreSQL for the tests: set DOCUMIND_TEST_DATABASE_URL or `pip install pgserver`")
    folder = tempfile.mkdtemp(prefix="documind_pg_")
    server = pgserver.get_server(folder, cleanup_mode="stop")
    try:
        yield server.get_uri()
    finally:
        server.cleanup()


@pytest.fixture()
def pg_accounts(monkeypatch, tmp_path, postgres_url):
    """accounts.py pointed at a fresh PostgreSQL schema + a temporary scans folder."""
    import psycopg
    from documind.api import accounts

    schema = "t_" + uuid.uuid4().hex[:12]
    with psycopg.connect(postgres_url, autocommit=True) as c:
        c.execute(f'CREATE SCHEMA "{schema}"')
    monkeypatch.setattr(accounts, "DB_URL", postgres_url)
    monkeypatch.setattr(accounts, "SCHEMA", schema)
    monkeypatch.setattr(accounts, "DATA_DIR", tmp_path)
    monkeypatch.setattr(accounts, "SCANS", tmp_path / "scans")
    yield accounts
    accounts.close_db()
    with psycopg.connect(postgres_url, autocommit=True) as c:
        c.execute(f'DROP SCHEMA "{schema}" CASCADE')
