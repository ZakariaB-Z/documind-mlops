"""Review queue (API): which documents start in the queue, validate / reject / put back, who can touch what, and the migration of older databases.
pytest -q tests/integration/test_review_queue.py      (needs PostgreSQL: DOCUMIND_TEST_DATABASE_URL, or `pip install pgserver`)
"""

import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from documind.api import accounts, main


@pytest.fixture()
def client(monkeypatch, tmp_path, pg_accounts):
    return TestClient(main.app)


def signup(client, email="gogo@example.com", name="Gogo"):
    r = client.post("/auth/register", json={"name": name, "email": email, "password": "secret-pass-1"})
    assert r.status_code == 200
    return {"Authorization": "Bearer " + r.json()["token"]}, r.json()["user"]


def fake_result(file="x.png", warnings=0, conf=0.95):
    return {
        "file": file,
        "doc_type": "invoice",
        "fields": [{"label": "TOTAL", "text": "10,00", "confidence": conf, "bbox": [0, 0, 1, 1]}],
        "items": [],
        "warnings": [{"code": f"w{i}", "message": f"warning {i}"} for i in range(warnings)],
        "row": {"file": file},
        "columns": ["file"],
    }


def three_documents(user):
    """clean + confident (auto), with a warning (pending), confident but one warning-free low-confidence field (pending)."""
    for name, w, c in (("clean.png", 0, 0.95), ("warned.png", 2, 0.95), ("unsure.png", 0, 0.5)):
        accounts.save_history(user, fake_result(name, w, c), 1000)


def test_documents_start_in_the_queue_only_when_they_need_a_look(client):
    h, user = signup(client)
    three_documents(user)
    rows = {r["file"]: r for r in client.get("/history", headers=h).json()}
    assert {k: v["status"] for k, v in rows.items()} == {
        "clean.png": "auto",
        "warned.png": "pending",
        "unsure.png": "pending",
    }
    assert rows["warned.png"]["reasons"] == ["warning 0", "warning 1"] and rows["clean.png"]["reasons"] == []
    q = client.get("/review", headers=h).json()
    assert q["counts"] == {"pending": 2, "validated": 0, "rejected": 0, "auto": 1}
    assert [r["file"] for r in q["items"]] == ["warned.png", "unsure.png"]  # the queue is oldest first
    assert client.get("/review/counts", headers=h).json() == q["counts"]


def test_validate_reject_and_put_back(client):
    h, user = signup(client)
    three_documents(user)
    ids = {r["file"]: r["id"] for r in client.get("/history", headers=h).json()}
    ok = client.post(
        f"/history/{ids['warned.png']}/review",
        json={"status": "validated", "note": "  total checked by hand "},
        headers=h,
    )
    assert ok.status_code == 200 and ok.json()["status"] == "validated" and ok.json()["counts"]["pending"] == 1
    assert client.post(f"/history/{ids['unsure.png']}/review", json={"status": "rejected"}, headers=h).json()[
        "counts"
    ] == {"pending": 0, "validated": 1, "rejected": 1, "auto": 1}
    v = client.get("/review?status=validated", headers=h).json()["items"]
    assert (
        [r["file"] for r in v] == ["warned.png"]
        and v[0]["review_note"] == "total checked by hand"
        and v[0]["reviewed_at"] > 0
    )
    assert client.get("/review", headers=h).json()["items"] == []
    back = client.post(f"/history/{ids['warned.png']}/review", json={"status": "pending"}, headers=h)
    assert back.status_code == 200
    item = client.get("/review", headers=h).json()["items"][0]
    assert item["file"] == "warned.png" and item["reviewed_at"] is None and item["review_note"] is None
    assert client.get(f"/history/{ids['warned.png']}", headers=h).json()["status"] == "pending"
    assert len(client.get("/review?status=all", headers=h).json()["items"]) == 3


def test_bad_requests_and_privacy(client):
    h, user = signup(client)
    other, _ = signup(client, "other@example.com", "Other")
    three_documents(user)
    hid = client.get("/review", headers=h).json()["items"][0]["id"]
    assert (
        client.post(f"/history/{hid}/review", json={"status": "auto"}, headers=h).status_code == 422
    )  # "auto" is the system's, not a choice
    assert client.post(f"/history/{hid}/review", json={"status": "maybe"}, headers=h).status_code == 422
    assert client.get("/review?status=nonsense", headers=h).status_code == 422
    assert client.post("/history/999999/review", json={"status": "validated"}, headers=h).status_code == 404
    assert (
        client.post(f"/history/{hid}/review", json={"status": "validated"}, headers=other).status_code == 404
    )  # someone else's document
    assert client.get("/review", headers=other).json()["counts"] == {
        "pending": 0,
        "validated": 0,
        "rejected": 0,
        "auto": 0,
    }
    assert client.get(f"/history/{hid}", headers=h).json()["status"] == "pending"
    for call in (
        lambda: client.get("/review"),
        lambda: client.get("/review/counts"),
        lambda: client.post(f"/history/{hid}/review", json={"status": "validated"}),
    ):
        assert call().status_code == 401


def test_the_status_travels_with_the_dataset_export(client):
    h, user = signup(client)
    three_documents(user)
    hid = client.get("/review", headers=h).json()["items"][0]["id"]
    client.post(f"/history/{hid}/review", json={"status": "validated"}, headers=h)
    z = zipfile.ZipFile(io.BytesIO(client.get("/dataset/export", headers=h).content))
    lines = [json.loads(x) for x in z.read("dataset.jsonl").decode().splitlines()]
    assert {x["file"]: x["review"] for x in lines} == {
        "clean.png": "auto",
        "warned.png": "validated",
        "unsure.png": "pending",
    }


def test_an_older_database_is_migrated_the_first_time_it_is_opened(client):
    """Rows saved before the review queue existed have no status: the same rule as for a new document gives them one."""
    h, user = signup(client)
    three_documents(user)
    accounts.q("ALTER TABLE history ALTER COLUMN status DROP NOT NULL")
    accounts.q("ALTER TABLE history DROP COLUMN reviewed_at, DROP COLUMN review_note")
    accounts.q("UPDATE history SET status=NULL")
    accounts.close_db()  # the next query opens the pool again and runs the schema
    rows = {r["file"]: r["status"] for r in client.get("/history", headers=h).json()}
    assert rows == {"clean.png": "auto", "warned.png": "pending", "unsure.png": "pending"}
    assert (
        client.post(
            f"/history/{client.get('/review', headers=h).json()['items'][0]['id']}/review",
            json={"status": "validated"},
            headers=h,
        ).status_code
        == 200
    )


def test_the_dataset_export_has_no_gst_columns(client):
    h, user = signup(client)
    res = fake_result("a.png")
    res["row"] = {
        "file": "a.png",
        "TOTAL": "118,00",
        "GST": "18,00",
        "GSTIN_BUYER": "27AAAPL1234C1ZV",
        "GSTIN_SELLER": "29BBBPL1234C1ZV",
    }
    accounts.save_history(user, res, 1000)
    z = zipfile.ZipFile(io.BytesIO(client.get("/dataset/export", headers=h).content))
    head = z.read("dataset_invoices.csv").decode("utf-8-sig").splitlines()[0].split(",")
    assert "TOTAL" in head and not {"GST", "GSTIN_BUYER", "GSTIN_SELLER", "GSTIN"} & set(head)
