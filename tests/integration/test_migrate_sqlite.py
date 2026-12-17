"""The SQLite -> PostgreSQL migration (scripts/migrate_sqlite_to_postgres.py).
pytest -q tests/test_migrate_sqlite.py
"""

import json
import sqlite3

import pytest

from scripts import migrate_sqlite_to_postgres as mig

OLD_SCHEMA = """CREATE TABLE users(id INTEGER PRIMARY KEY, email TEXT UNIQUE, name TEXT, salt TEXT, pw TEXT, created REAL);
CREATE TABLE sessions(token TEXT PRIMARY KEY, user_id INTEGER, created REAL);
CREATE TABLE history(id INTEGER PRIMARY KEY, user_id INTEGER, file TEXT, created REAL, n_fields INT, conf REAL, n_items INT, total TEXT, ms INT, result TEXT, img TEXT, doc_type TEXT DEFAULT 'invoice');"""


@pytest.fixture()
def old_db(tmp_path, pg_accounts):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript(OLD_SCHEMA)
    con.execute(
        "INSERT INTO users VALUES(1,'a@x.com','Ada','00ff','hash-a',1700000000.5),(7,'b@x.com','Bob','11ee','hash-b',1700000100.0)"
    )
    con.execute("INSERT INTO sessions VALUES('tok-a',1,1700000200.0),('tok-orphan',99,1700000300.0)")
    res = json.dumps(
        {
            "file": "f.png",
            "doc_type": "cheque",
            "fields": [{"label": "AMOUNT", "text": "10", "confidence": 0.9}],
            "items": [],
            "warnings": [{"code": "w", "message": "m"}],
            "x": float("nan"),
        }
    )
    # a Windows path of the computer that wrote the file, a missing picture, no picture at all, a row with no doc_type, an orphan, a broken result
    con.execute(
        "INSERT INTO history VALUES(2,1,'f.png',1700000400.0,1,0.9,0,'10',120,?,?,'cheque')",
        (res, r"C:\Users\aa\Downloads\documind\data\scans\1\2.png"),
    )
    con.execute(
        "INSERT INTO history VALUES(3,1,'gone.png',1700000500.0,1,0.8,0,'5',90,?,?,'invoice')",
        (res, r"C:\old\data\scans\1\3.png"),
    )
    con.execute(
        "INSERT INTO history VALUES(4,7,'plain.png',1700000600.0,0,0.0,0,'',10,?,NULL,NULL)",
        (json.dumps({"fields": []}),),
    )
    con.execute("INSERT INTO history VALUES(5,99,'orphan.png',1700000700.0,0,0.0,0,'',10,'{}',NULL,'invoice')")
    con.execute("INSERT INTO history VALUES(6,1,'broken.png',1700000800.0,0,0.0,0,'',10,'not json',NULL,'invoice')")
    con.commit()
    con.close()
    (pg_accounts.SCANS / "1").mkdir(parents=True)
    (pg_accounts.SCANS / "1" / "2.png").write_bytes(b"png-bytes")
    return path


def test_everything_is_copied_with_ids_and_the_bad_rows_are_reported(old_db, pg_accounts):
    r = mig.migrate(old_db, log=lambda *_: None)
    assert (r["users"], r["sessions"], r["history"], r["skipped_sessions"], r["skipped_history"]) == (2, 1, 3, 1, 2)
    assert r["scans_found"] == 1 and r["scans_missing"] == [3]
    q = pg_accounts.q
    assert [(u["id"], u["email"], u["pw"], u["salt"]) for u in q("SELECT * FROM users ORDER BY id")[0]] == [
        (1, "a@x.com", "hash-a", "00ff"),
        (7, "b@x.com", "hash-b", "11ee"),
    ]
    rows = {h["id"]: h for h in q("SELECT * FROM history ORDER BY id")[0]}
    assert sorted(rows) == [2, 3, 4]
    assert (
        rows[2]["img"] == "1/2.png" and rows[3]["img"] is None and rows[4]["img"] is None
    )  # portable relative path; a missing picture is not invented
    assert rows[2]["doc_type"] == "cheque" and rows[4]["doc_type"] == "invoice"  # NULL doc_type -> the old default
    assert (
        rows[2]["result"]["fields"][0]["text"] == "10" and rows[2]["result"]["x"] is None
    )  # JSONB, NaN turned into null


def test_new_rows_do_not_reuse_migrated_ids(old_db, pg_accounts):
    mig.migrate(old_db, log=lambda *_: None)
    new_user = pg_accounts.q(
        "INSERT INTO users(email,name,salt,pw,created) VALUES('c@x.com','Cy','s','p',1) RETURNING id"
    )[1]
    assert new_user == 8  # after the highest migrated id (7)
    pg_accounts.save_history({"id": 1}, {"file": "n.png", "doc_type": "invoice", "fields": []}, 5, b"x")
    assert (
        pg_accounts.q("SELECT MAX(id) AS m FROM history")[0][0]["m"] == 5
    )  # the migrated history ids are 2, 3, 4: the next one is 5


def test_it_refuses_to_merge_into_a_used_database_and_is_idempotent_with_force(old_db, pg_accounts):
    mig.migrate(old_db, log=lambda *_: None)
    with pytest.raises(SystemExit):
        mig.migrate(old_db, log=lambda *_: None)
    mig.migrate(old_db, force=True, log=lambda *_: None)
    assert (
        pg_accounts.q("SELECT COUNT(*) AS n FROM users")[0][0]["n"] == 2
        and pg_accounts.q("SELECT COUNT(*) AS n FROM history")[0][0]["n"] == 3
    )


def test_dry_run_writes_nothing_and_the_old_file_is_never_changed(old_db, pg_accounts):
    before = old_db.read_bytes()
    r = mig.migrate(old_db, dry_run=True, log=lambda *_: None)
    assert r["dry_run"] and r["history"] == 3
    assert pg_accounts.q("SELECT COUNT(*) AS n FROM users")[0][0]["n"] == 0
    mig.migrate(old_db, log=lambda *_: None)
    assert old_db.read_bytes() == before


def test_migrated_scan_is_served_and_deleted_with_its_row(old_db, pg_accounts):
    from fastapi.testclient import TestClient
    from documind.api import main

    mig.migrate(old_db, log=lambda *_: None)
    c = TestClient(main.app)
    h = {"Authorization": "Bearer " + pg_accounts._session(1, "Ada", "a@x.com")["token"]}
    assert c.get("/scans/2/image", headers=h).content == b"png-bytes"
    assert c.get("/scans/3/image", headers=h).status_code == 404  # no picture for that row
    assert c.delete("/history/3", headers=h).status_code == 200  # deleting a row without a picture no longer fails
    assert c.delete("/history/2", headers=h).status_code == 200 and not (pg_accounts.SCANS / "1" / "2.png").exists()
