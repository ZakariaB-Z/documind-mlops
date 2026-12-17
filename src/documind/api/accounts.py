"""Accounts, sessions, extraction history, review queue and dataset report (PostgreSQL).

The connection comes from DATABASE_URL (see `documind/config.py` and `.env.example`):
    postgresql://documind:documind@localhost:5432/documind
The tables are created on the first call (`init_db()`), so an empty database is enough. To bring the accounts and the history of an older
SQLite installation (data/documind.db) over, run:  python -m scripts.migrate_sqlite_to_postgres
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import math
import mimetypes
import re
import secrets
import threading
import time
import zipfile
from pathlib import Path

import psycopg
from fastapi import APIRouter, Depends, Header, HTTPException, Path as PathParam
from fastapi.responses import Response
from psycopg import errors as pgerrors
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from ..config import DATA_DIR, DATABASE_URL, REPORTS_DIR
from ..inference.export import keep_columns
from .schemas import (
    Delete,
    Login,
    OkResponse,
    Password,
    Register,
    Rename,
    ReviewIn,
    ReviewQueueOut,
    ReviewUpdateOut,
    SessionOut,
    UserOut,
)

DB_URL = DATABASE_URL  # tests point this at a throw-away database
SCHEMA: str | None = (
    None  # optional PostgreSQL schema (the tests use one schema per test); None = the default search_path
)
SCANS = DATA_DIR / "scans"  # one folder per account: the original images/PDFs of every scan
router = APIRouter()

# ---- review queue: every stored document has a review status. A document with a warning or a low average confidence starts "pending" (a person must look at
# it); a clean, confident one starts "auto" (nothing to do). The person then sets "validated" or "rejected" (or puts it back to "pending").
REVIEW_CONF = 0.85  # below this average confidence a document goes to the queue
REVIEW_STATUSES = ("pending", "validated", "rejected", "auto")
REVIEW_SETTABLE = (
    "pending",
    "validated",
    "rejected",
)  # what a person can choose ("auto" is only ever set by the system)
_SCHEMA_SQL = (
    """
CREATE TABLE IF NOT EXISTS users(
  id      BIGSERIAL PRIMARY KEY,
  email   TEXT NOT NULL UNIQUE,
  name    TEXT NOT NULL,
  salt    TEXT NOT NULL,
  pw      TEXT NOT NULL,
  created DOUBLE PRECISION NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(
  token   TEXT PRIMARY KEY,
  user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created DOUBLE PRECISION NOT NULL);
CREATE TABLE IF NOT EXISTS history(
  id       BIGSERIAL PRIMARY KEY,
  user_id  BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  file     TEXT,
  created  DOUBLE PRECISION NOT NULL,
  n_fields INTEGER,
  conf     DOUBLE PRECISION,
  n_items  INTEGER,
  total    TEXT,
  ms       INTEGER,
  result   JSONB NOT NULL,
  img      TEXT,
  doc_type TEXT NOT NULL DEFAULT 'invoice');
CREATE INDEX IF NOT EXISTS history_user_idx ON history(user_id, id DESC);
CREATE INDEX IF NOT EXISTS sessions_user_idx ON sessions(user_id);
"""
    + f"""
ALTER TABLE history ADD COLUMN IF NOT EXISTS status TEXT;
ALTER TABLE history ADD COLUMN IF NOT EXISTS reviewed_at DOUBLE PRECISION;
ALTER TABLE history ADD COLUMN IF NOT EXISTS review_note TEXT;
UPDATE history SET status = CASE
    WHEN COALESCE(CASE WHEN jsonb_typeof(result->'warnings') = 'array' THEN jsonb_array_length(result->'warnings') END, 0) > 0 OR COALESCE(conf, 0) < {REVIEW_CONF}
    THEN 'pending' ELSE 'auto' END
  WHERE status IS NULL;
ALTER TABLE history ALTER COLUMN status SET DEFAULT 'auto';
ALTER TABLE history ALTER COLUMN status SET NOT NULL;
CREATE INDEX IF NOT EXISTS history_review_idx ON history(user_id, status, id);
"""
)

_pools: dict[tuple[str, str | None], ConnectionPool] = {}
_pools_lock = threading.Lock()


def _pool() -> ConnectionPool:
    """One connection pool per (database, schema); the tables are created the first time a pool is opened."""
    key = (DB_URL, SCHEMA)
    pool = _pools.get(key)
    if pool is not None:
        return pool
    with _pools_lock:
        pool = _pools.get(key)
        if pool is None:
            schema = SCHEMA

            def configure(conn: psycopg.Connection) -> None:
                if schema:
                    conn.execute(f'SET search_path TO "{schema}"')
                    conn.commit()

            pool = ConnectionPool(
                DB_URL, min_size=1, max_size=10, kwargs={"row_factory": dict_row}, configure=configure, open=False
            )
            pool.open(wait=True, timeout=10)  # raises PoolTimeout if PostgreSQL cannot be reached (the API answers 503)
            with pool.connection() as c:
                c.execute(
                    "SELECT pg_advisory_xact_lock(727274)"
                )  # several server processes may start at once: one creates the tables
                c.execute(_SCHEMA_SQL)
            _pools[key] = pool
    return pool


def init_db() -> None:
    """Connect and create the tables if needed (called when the API starts; q() also does it lazily)."""
    _pool()


def close_db() -> None:
    with _pools_lock:
        for pool in _pools.values():
            pool.close()
        _pools.clear()


def q(sql: str, args: tuple = ()):
    """Runs one statement in its own transaction. Returns (rows as dicts, id): the id is the `RETURNING id` of an INSERT, else None."""
    with _pool().connection() as c:
        cur = c.execute(sql, args)
        rows = cur.fetchall() if cur.description else []
    return rows, (rows[0]["id"] if rows and "id" in rows[0] and "RETURNING" in sql.upper() else None)


def _clean(o):
    """JSONB refuses NaN / Infinity and \u0000: turn them into null / nothing before storing."""
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, str):
        return o.replace("\x00", "")
    return o


def _jsonb(o) -> Jsonb:
    return Jsonb(_clean(o), dumps=lambda v: json.dumps(v, ensure_ascii=False, default=str))


def _as_dict(v) -> dict:
    """The `result` column is JSONB (psycopg gives a dict back); rows copied from an old SQLite file may still be a JSON string."""
    return json.loads(v) if isinstance(v, (str, bytes)) else (v or {})


def _scan_path(img: str | None) -> Path | None:
    """History rows keep the scan's path RELATIVE to data/scans (e.g. "1/42.png"), so the database stays valid when the project moves to another
    computer or the database server runs elsewhere. Rows written by older versions hold an absolute path: those still work.
    """
    if not img:
        return None
    path = Path(img)
    return path if path.is_absolute() else SCANS / path


def _remove_scan(img: str | None) -> None:
    path = _scan_path(img)
    if path is not None:
        path.unlink(missing_ok=True)


def _hash(pw: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()


def _session(uid: int, name: str, email: str) -> dict:
    tok = secrets.token_urlsafe(32)
    q("INSERT INTO sessions(token,user_id,created) VALUES(%s,%s,%s)", (tok, uid, time.time()))
    return {"token": tok, "user": {"id": uid, "name": name, "email": email}}


def user_or_none(authorization: str | None = Header(None)):
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    rows, _ = q(
        "SELECT u.id,u.name,u.email FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token=%s",
        (authorization[7:].strip(),),
    )
    return dict(rows[0]) if rows else None


def current_user(user=Depends(user_or_none)):
    if not user:
        raise HTTPException(401, "Please sign in")
    return user


@router.post("/auth/register", response_model=SessionOut)
def register(b: Register):
    email, name = b.email.strip().lower(), b.name.strip()
    if "@" not in email or len(name) < 2 or len(b.password) < 8:
        raise HTTPException(422, "Enter a name, a valid email and a password of at least 8 characters")
    salt = secrets.token_hex(16)
    try:
        _, uid = q(
            "INSERT INTO users(email,name,salt,pw,created) VALUES(%s,%s,%s,%s,%s) RETURNING id",
            (email, name, salt, _hash(b.password, salt), time.time()),
        )
    except pgerrors.UniqueViolation:
        raise HTTPException(409, "An account with this email already exists")
    return _session(uid, name, email)


@router.post("/auth/login", response_model=SessionOut)
def login(b: Login):
    rows, _ = q("SELECT * FROM users WHERE email=%s", (b.email.strip().lower(),))
    if not rows or not hmac.compare_digest(rows[0]["pw"], _hash(b.password, rows[0]["salt"])):
        raise HTTPException(401, "Wrong email or password")
    u = rows[0]
    return _session(u["id"], u["name"], u["email"])


@router.get("/auth/me", response_model=UserOut)
def me(user=Depends(current_user)):
    rows, _ = q("SELECT created FROM users WHERE id=%s", (user["id"],))
    return {**user, "created": rows[0]["created"] if rows else None}


def _check_password(uid: int, password: str) -> None:
    rows, _ = q("SELECT salt,pw FROM users WHERE id=%s", (uid,))
    if not rows or not hmac.compare_digest(rows[0]["pw"], _hash(password, rows[0]["salt"])):
        raise HTTPException(401, "Wrong password")


@router.patch("/auth/me", response_model=UserOut)
def rename(b: Rename, user=Depends(current_user)):
    name = b.name.strip()
    if len(name) < 2:
        raise HTTPException(422, "Enter a name of at least 2 characters")
    q("UPDATE users SET name=%s WHERE id=%s", (name, user["id"]))
    return me({**user, "name": name})


@router.post("/auth/password", response_model=OkResponse)
def change_password(b: Password, authorization: str | None = Header(None), user=Depends(current_user)):
    """Needs the current password. Every OTHER session of the account is closed (a stolen token stops working); the one making the request stays open."""
    _check_password(user["id"], b.current)
    if len(b.new) < 8:
        raise HTTPException(422, "The new password must have at least 8 characters")
    salt = secrets.token_hex(16)
    q("UPDATE users SET salt=%s, pw=%s WHERE id=%s", (salt, _hash(b.new, salt), user["id"]))
    q("DELETE FROM sessions WHERE user_id=%s AND token<>%s", (user["id"], (authorization or "")[7:].strip()))
    return {"ok": True}


@router.post("/auth/delete", response_model=OkResponse)
def delete_account(b: Delete, user=Depends(current_user)):
    """Deletes the account, its sessions, its history and the stored scans. Needs the password."""
    _check_password(user["id"], b.password)
    for r in q("SELECT img FROM history WHERE user_id=%s", (user["id"],))[0]:
        _remove_scan(r["img"])
    q("DELETE FROM history WHERE user_id=%s", (user["id"],))
    q("DELETE FROM sessions WHERE user_id=%s", (user["id"],))
    q("DELETE FROM users WHERE id=%s", (user["id"],))
    return {"ok": True}


@router.post("/auth/logout", response_model=OkResponse)
def logout(authorization: str | None = Header(None), user=Depends(current_user)):
    q("DELETE FROM sessions WHERE token=%s", (authorization[7:].strip(),))
    return {"ok": True}


def save_history(user: dict | None, result: dict, ms: int, data: bytes | None = None) -> None:
    """Called by /extract: stores the result AND the original scan for the signed-in user (nothing for anonymous calls)."""
    if not user:
        return
    F = result.get("fields", [])
    total = next(
        (f["text"] for f in F if f["label"] in ("TOTAL", "AMOUNT")), ""
    )  # invoices / receipts: TOTAL, cheques: AMOUNT
    conf = sum(f.get("confidence", 0) for f in F) / len(F) if F else 0.0
    status = (
        "pending" if result.get("warnings") or conf < REVIEW_CONF else "auto"
    )  # same rule as the migration in _SCHEMA_SQL
    _, hid = q(
        "INSERT INTO history(user_id,file,created,n_fields,conf,n_items,total,ms,result,doc_type,status) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
        (
            user["id"],
            result.get("file", "document"),
            time.time(),
            len(F),
            conf,
            len(result.get("items", [])),
            total,
            ms,
            _jsonb(result),
            result.get("doc_type", "invoice"),
            status,
        ),
    )
    if data:
        ext = re.sub(r"[^a-z0-9.]", "", Path(result.get("file", "")).suffix.lower())[:6] or ".bin"
        rel = f"{user['id']}/{hid}{ext}"  # relative to data/scans, always with "/"
        path = SCANS / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        q("UPDATE history SET img=%s WHERE id=%s", (rel, hid))


# The lists only need the warnings (and, for the statistics, the fields) of each result: asking PostgreSQL for just those parts, not the whole stored result
# (every item and box), keeps /history, /review and /stats fast when the history is long. A row copied from an old SQLite file may hold the whole result as a
# JSON string: for those the whole value comes back and Python picks the parts (see _parts).
_WARNINGS_SQL = "CASE WHEN jsonb_typeof(result) = 'object' THEN result->'warnings' ELSE result END AS warnings"
_FIELDS_SQL = "CASE WHEN jsonb_typeof(result) = 'object' THEN result->'fields' ELSE result END AS fields"
_LIST_COLUMNS = (
    "id,file,created,n_fields,conf,n_items,total,ms,COALESCE(doc_type,'invoice') AS doc_type,img IS NOT NULL AS has_img,status,reviewed_at,review_note,"
    + _WARNINGS_SQL
)


def _parts(r: dict) -> tuple[list, list]:
    """(warnings, fields) of a row read with _WARNINGS_SQL / _FIELDS_SQL (the second may be missing: then []). Never raises: a damaged value counts as empty."""
    try:
        for v in (r.get("fields"), r.get("warnings")):
            if isinstance(v, (str, bytes)):  # old SQLite row: the whole result as a JSON string
                doc = json.loads(v)
                return list(doc.get("warnings") or []), list(doc.get("fields") or [])
        w, f = r.get("warnings"), r.get("fields")
        return (w if isinstance(w, list) else []), (f if isinstance(f, list) else [])
    except (ValueError, TypeError, AttributeError):
        return [], []


def _list_row(r: dict) -> dict:
    """A history row as the lists show it: the warnings are replaced by their number and the first three messages (why it needs a look)."""
    d = dict(r)
    warns = _parts(d)[0]
    d.pop("warnings", None)
    d["n_warnings"] = len(warns)
    d["reasons"] = [str(w.get("message") or w.get("code") or "") for w in warns[:3] if isinstance(w, dict)]
    return d


@router.get("/history")
def history(user=Depends(current_user)):
    rows, _ = q(f"SELECT {_LIST_COLUMNS} FROM history WHERE user_id=%s ORDER BY id DESC LIMIT 300", (user["id"],))
    return [_list_row(r) for r in rows]


@router.get("/history/{hid}")
def history_item(hid: int = PathParam(..., gt=0), user=Depends(current_user)):
    rows, _ = q("SELECT * FROM history WHERE id=%s AND user_id=%s", (hid, user["id"]))
    if not rows:
        raise HTTPException(404, "Not found")
    r = dict(rows[0])
    r["result"] = _as_dict(r["result"])
    r["has_img"] = bool(r.pop("img"))
    return r


@router.delete("/history/{hid}", response_model=OkResponse)
def history_delete(hid: int = PathParam(..., gt=0), user=Depends(current_user)):
    for r in q("SELECT img FROM history WHERE id=%s AND user_id=%s", (hid, user["id"]))[0]:
        _remove_scan(r["img"])
    q("DELETE FROM history WHERE id=%s AND user_id=%s", (hid, user["id"]))
    return {"ok": True}


def _review_counts(uid: int) -> dict:
    rows, _ = q("SELECT status, COUNT(*) AS n FROM history WHERE user_id=%s GROUP BY status", (uid,))
    counts = {k: 0 for k in REVIEW_STATUSES}
    for r in rows:
        counts[r["status"]] = int(r["n"])
    return counts


@router.get("/review/counts")
def review_counts(user=Depends(current_user)):
    """How many documents are in each review status (the sidebar badge)."""
    return _review_counts(user["id"])


@router.get("/review", response_model=ReviewQueueOut)
def review_queue(status: str = "pending", user=Depends(current_user)):
    """The documents in one review status ("all" for every one) with the counts of every status. The queue itself ("pending") is oldest first, so the
    person works through it in the order the documents arrived; the other lists are newest first."""
    if status != "all" and status not in REVIEW_STATUSES:
        raise HTTPException(422, "status must be one of: " + ", ".join((*REVIEW_STATUSES, "all")))
    if status == "all":
        rows, _ = q(f"SELECT {_LIST_COLUMNS} FROM history WHERE user_id=%s ORDER BY id DESC LIMIT 300", (user["id"],))
    elif status == "pending":
        rows, _ = q(
            f"SELECT {_LIST_COLUMNS} FROM history WHERE user_id=%s AND status=%s ORDER BY id ASC LIMIT 300",
            (user["id"], status),
        )
    else:
        rows, _ = q(
            f"SELECT {_LIST_COLUMNS} FROM history WHERE user_id=%s AND status=%s ORDER BY id DESC LIMIT 300",
            (user["id"], status),
        )
    return {"counts": _review_counts(user["id"]), "items": [_list_row(r) for r in rows]}


@router.post("/history/{hid}/review", response_model=ReviewUpdateOut)
def history_review(b: ReviewIn, hid: int = PathParam(..., gt=0), user=Depends(current_user)):
    """Validate or reject a document (with an optional note), or put it back in the queue. Only the owner can."""
    status = b.status.strip().lower()
    if status not in REVIEW_SETTABLE:
        raise HTTPException(422, "status must be one of: " + ", ".join(REVIEW_SETTABLE))
    note = b.note.replace("\x00", "").strip()[:500]
    rows, _ = q(
        "UPDATE history SET status=%s, reviewed_at=%s, review_note=%s WHERE id=%s AND user_id=%s RETURNING id",
        (status, None if status == "pending" else time.time(), note or None, hid, user["id"]),
    )
    if not rows:
        raise HTTPException(404, "Not found")
    return {"ok": True, "status": status, "counts": _review_counts(user["id"])}


def _accumulate_stats_row(
    r: dict,
    now: float,
    by_type: dict[str, int],
    per_day: dict[str, int],
    per_day_type: dict[str, dict[str, int]],
    sec_sum: dict[str, float],
    warn_by_type: dict[str, int],
    codes: dict[str, int],
    field_conf: dict[str, list[float]],
    hist: list[int],
    heat: list[list[int]],
) -> int:
    t = r["doc_type"]
    by_type[t] = by_type.get(t, 0) + 1
    sec_sum[t] = sec_sum.get(t, 0.0) + (r["ms"] or 0) / 1000
    hist[min(9, int((r["conf"] or 0) * 10))] += 1
    lt = time.localtime(r["created"])
    heat[lt.tm_wday][lt.tm_hour] += 1
    day = time.strftime("%Y-%m-%d", lt)
    if r["created"] >= now - 30 * 86400:
        per_day[day] = per_day.get(day, 0) + 1
    if r["created"] >= now - 90 * 86400:
        per_day_type.setdefault(day, {})[t] = per_day_type.get(day, {}).get(t, 0) + 1
    warns, fields = _parts(r)
    for w in warns:
        codes[w.get("code", "?")] = codes.get(w.get("code", "?"), 0) + 1
    for f in fields:
        if f.get("label") and f.get("confidence") is not None:
            field_conf.setdefault(f["label"], []).append(float(f["confidence"]))
    if warns:
        warn_by_type[t] = warn_by_type.get(t, 0) + 1
        return 1
    return 0


@router.get("/stats")
def stats(user=Depends(current_user)):
    """Everything the profile and dashboard pages draw: totals, documents per day (30 days) and per day and type (90 days), confidence histogram, time and warnings by type,
    the checks that fail most, the fields read with the lowest confidence, a weekday x hour activity map and the latest documents.
    """
    rows, _ = q(
        f"SELECT id,file,created,conf,ms,COALESCE(doc_type,'invoice') AS doc_type,{_WARNINGS_SQL},{_FIELDS_SQL} FROM history WHERE user_id=%s ORDER BY id",
        (user["id"],),
    )
    by_type: dict[str, int] = {}
    per_day: dict[str, int] = {}
    per_day_type: dict[str, dict[str, int]] = {}
    sec_sum: dict[str, float] = {}
    warn_by_type: dict[str, int] = {}
    codes: dict[str, int] = {}
    field_conf: dict[str, list[float]] = {}
    hist = [0] * 10
    heat = [[0] * 24 for _ in range(7)]
    warn = 0
    now = time.time()
    for r in rows:
        warn += _accumulate_stats_row(
            r, now, by_type, per_day, per_day_type, sec_sum, warn_by_type, codes, field_conf, hist, heat
        )
    n = len(rows)
    weakest = sorted(
        ({"label": k, "avg": round(sum(v) / len(v), 4), "n": len(v)} for k, v in field_conf.items() if len(v) >= 3),
        key=lambda d: d["avg"],
    )[:8]
    recent = [
        {"id": r["id"], "file": r["file"], "doc_type": r["doc_type"], "created": r["created"], "conf": r["conf"] or 0.0}
        for r in reversed(rows[-6:])
    ]
    return {
        "documents": n,
        "by_type": by_type,
        "avg_confidence": round(sum(r["conf"] or 0 for r in rows) / n, 4) if n else 0.0,
        "avg_seconds": round(sum(r["ms"] or 0 for r in rows) / n / 1000, 2) if n else 0.0,
        "with_warnings": warn,
        "per_day": per_day,
        "per_day_type": per_day_type,
        "confidence_hist": hist,
        "seconds_by_type": {t: round(sec_sum[t] / by_type[t], 2) for t in by_type},
        "warnings_by_type": warn_by_type,
        "warning_codes": sorted(codes.items(), key=lambda kv: -kv[1])[:8],
        "weakest_fields": weakest,
        "heatmap": heat,
        "recent": recent,
        "first": rows[0]["created"] if n else None,
        "last": rows[-1]["created"] if n else None,
    }


@router.get("/scans/{hid}/image")
def scan_image(hid: int = PathParam(..., gt=0), user=Depends(current_user)):
    rows, _ = q("SELECT img FROM history WHERE id=%s AND user_id=%s", (hid, user["id"]))
    p = _scan_path(rows[0]["img"]) if rows else None
    if p is None or not p.exists():
        raise HTTPException(404, "No image stored for this scan")
    return Response(p.read_bytes(), media_type=mimetypes.guess_type(p.name)[0] or "application/octet-stream")


@router.get("/dataset/export")
def dataset_export(user=Depends(current_user)):
    """The signed-in user's scans as a dataset: images/ + dataset.jsonl (fields, items, doc_type, review status) + ONE csv PER TYPE
    (dataset_invoices.csv, dataset_receipts.csv): the columns of different document types are never mixed in one file.
    """
    rows, _ = q(
        "SELECT id,file,created,img,result,status,COALESCE(doc_type,'invoice') AS doc_type FROM history WHERE user_id=%s ORDER BY id",
        (user["id"],),
    )
    buf, tables = io.BytesIO(), {}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        lines = []
        for r in rows:
            res, name = _as_dict(r["result"]), None
            scan = _scan_path(r["img"])
            if scan is not None and scan.exists():
                name = f"images/{r['id']}_{re.sub(r'[^A-Za-z0-9._-]', '_', r['file'])}"
                z.write(scan, name)
            lines.append(
                json.dumps(
                    {
                        "id": r["id"],
                        "doc_type": r["doc_type"],
                        "file": r["file"],
                        "image": name,
                        "created": r["created"],
                        "review": r["status"],
                        "fields": res.get("fields", []),
                        "items": res.get("items", []),
                    },
                    ensure_ascii=False,
                )
            )
            tables.setdefault(r["doc_type"], []).append({"id": r["id"], "image": name or "", **res.get("row", {})})
        z.writestr("dataset.jsonl", "\n".join(lines))
        for doc_type, table in tables.items():
            keys = keep_columns(list(dict.fromkeys(k for t in table for k in t)))
            out = io.StringIO()
            w = csv.DictWriter(out, keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(table)
            z.writestr(f"dataset_{doc_type}s.csv", "\ufeff" + out.getvalue())
    return Response(
        buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="documind_dataset.zip"'},
    )


@router.get("/dataset")
def dataset():
    """Public: the invoice detector's training report (scores per field)."""
    p = REPORTS_DIR / "invoices_report.json"
    if not p.exists():
        raise HTTPException(404, "No training report yet: run python -m documind.training.train_invoices")
    r = json.loads(p.read_text(encoding="utf-8"))
    r.pop("details", None)
    return r
