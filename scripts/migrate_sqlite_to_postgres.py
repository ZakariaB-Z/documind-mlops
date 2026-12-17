"""Copy the accounts, sessions and history of the old SQLite file (data/documind.db) into PostgreSQL.

    python -m scripts.migrate_sqlite_to_postgres                         # data/documind.db -> DATABASE_URL (.env)
    python -m scripts.migrate_sqlite_to_postgres --sqlite other.db --database-url postgresql://user:pw@host:5432/documind
    python -m scripts.migrate_sqlite_to_postgres --dry-run               # reads everything, writes nothing, prints what would happen

* Everything is copied in ONE transaction: it either all arrives or nothing changes.
* The ids are kept (a history row keeps its number, the scan files keep their names) and the PostgreSQL counters are moved past them.
* Passwords are copied as they are (salted PBKDF2 hashes, same algorithm): nobody has to reset anything. Open sessions stay open.
* The old file stored the scan path as an absolute path of the computer it was written on (C:\\Users\\...\\data\\scans\\1\\2.png). The new column holds
  the path relative to data/scans ("1/2.png"): the file is looked up by name in data/scans/<user id>/ here. A row whose scan cannot be found keeps its
  fields and loses only the picture (listed at the end).
* Safe to run twice: rows that already exist (same id) are skipped. If PostgreSQL already has users, add --force to confirm that you want to merge.
* The SQLite file is only read, never changed or deleted.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(
            0, _p
        )  # `python scripts/migrate_sqlite_to_postgres.py` works as well as `python -m scripts....`

from documind.api import accounts  # noqa: E402
from documind.config import DATA_DIR  # noqa: E402


def _columns(con: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}


def _relative_scan(img: str | None, user_id: int, scans: Path) -> tuple[str | None, str]:
    """(path to store, status) with status in: none | ok | missing."""
    if not img:
        return None, "none"
    name = img.replace("\\", "/").rsplit("/", 1)[-1]  # the old path may be a Windows path, even when this runs on Linux
    if name and (scans / str(user_id) / name).is_file():
        return f"{user_id}/{name}", "ok"
    old = Path(img)
    if old.is_absolute() and old.is_file():  # the old absolute path still works on this computer: keep it as it is
        try:
            return old.relative_to(scans).as_posix(), "ok"
        except ValueError:
            return str(old), "ok"
    return None, "missing"


def migrate(
    sqlite_path: Path, scans: Path | None = None, dry_run: bool = False, force: bool = False, log=print
) -> dict:
    scans = Path(scans) if scans else accounts.SCANS
    if not Path(sqlite_path).is_file():
        raise SystemExit(f"SQLite file not found: {sqlite_path}")
    src = sqlite3.connect(
        f"file:{Path(sqlite_path).as_posix()}?mode=ro", uri=True
    )  # read-only: the old file is never touched
    src.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        users = [dict(r) for r in src.execute("SELECT * FROM users ORDER BY id")] if "users" in tables else []
        sessions = (
            [dict(r) for r in src.execute("SELECT * FROM sessions ORDER BY created")] if "sessions" in tables else []
        )
        history = [dict(r) for r in src.execute("SELECT * FROM history ORDER BY id")] if "history" in tables else []
        has_img, has_type = "img" in _columns(src, "history"), "doc_type" in _columns(src, "history")
    finally:
        src.close()

    user_ids = {u["id"] for u in users}
    report = {
        "users": len(users),
        "sessions": 0,
        "history": 0,
        "skipped_sessions": 0,
        "skipped_history": 0,
        "scans_found": 0,
        "scans_missing": [],
        "dry_run": dry_run,
    }

    if not dry_run:
        existing = accounts.q("SELECT COUNT(*) AS n FROM users")[0][0]["n"]
        if existing and not force:
            raise SystemExit(
                f"PostgreSQL already has {existing} user(s). Nothing was changed. Add --force to merge (rows whose id already exists are skipped)."
            )

    rows_history = []
    for h in history:
        if h["user_id"] not in user_ids:
            report["skipped_history"] += 1
            log(f"  skipped history #{h['id']}: its account #{h['user_id']} does not exist")
            continue
        try:
            result = json.loads(h["result"]) if isinstance(h["result"], (str, bytes)) else (h["result"] or {})
        except ValueError:
            report["skipped_history"] += 1
            log(f"  skipped history #{h['id']}: the stored result is not valid JSON")
            continue
        img, status = _relative_scan(h.get("img") if has_img else None, h["user_id"], scans)
        if status == "ok":
            report["scans_found"] += 1
        elif status == "missing":
            report["scans_missing"].append(h["id"])
        rows_history.append(
            (
                h["id"],
                h["user_id"],
                h["file"],
                h["created"] or 0.0,
                h["n_fields"],
                h["conf"],
                h["n_items"],
                h["total"],
                h["ms"],
                accounts._jsonb(result),
                img,
                (h.get("doc_type") if has_type else None) or "invoice",
            )
        )
    rows_sessions = [(s["token"], s["user_id"], s["created"] or 0.0) for s in sessions if s["user_id"] in user_ids]
    report["skipped_sessions"] = len(sessions) - len(rows_sessions)
    report["sessions"], report["history"] = len(rows_sessions), len(rows_history)

    if dry_run:
        return report

    with accounts._pool().connection() as c:  # one transaction: committed when the block ends, rolled back on any error
        with c.cursor() as cur:
            cur.executemany(
                "INSERT INTO users(id,email,name,salt,pw,created) VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                [(u["id"], u["email"], u["name"], u["salt"], u["pw"], u["created"] or 0.0) for u in users],
            )
            cur.executemany(
                "INSERT INTO sessions(token,user_id,created) VALUES(%s,%s,%s) ON CONFLICT DO NOTHING", rows_sessions
            )
            cur.executemany(
                "INSERT INTO history(id,user_id,file,created,n_fields,conf,n_items,total,ms,result,img,doc_type) "
                "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                rows_history,
            )
            for table in ("users", "history"):  # the next INSERT must not reuse an id that was just copied
                cur.execute(
                    f"SELECT setval(pg_get_serial_sequence('{table}','id'), GREATEST(COALESCE((SELECT MAX(id) FROM {table}), 1), 1), "
                    f"(SELECT MAX(id) FROM {table}) IS NOT NULL)"
                )
    after = {t: accounts.q(f"SELECT COUNT(*) AS n FROM {t}")[0][0]["n"] for t in ("users", "sessions", "history")}
    report["postgres_rows"] = after
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--sqlite", default=str(DATA_DIR / "documind.db"), help="the old SQLite file (default: data/documind.db)"
    )
    ap.add_argument(
        "--database-url",
        default=None,
        help="postgresql://user:password@host:port/database (default: DATABASE_URL from .env)",
    )
    ap.add_argument("--scans", default=None, help="folder of the scanned files (default: data/scans)")
    ap.add_argument("--dry-run", action="store_true", help="read and check everything, write nothing")
    ap.add_argument(
        "--force", action="store_true", help="copy even if PostgreSQL already has users (existing ids are skipped)"
    )
    args = ap.parse_args(argv)
    if args.database_url:
        accounts.DB_URL = args.database_url
    try:
        r = migrate(Path(args.sqlite), Path(args.scans) if args.scans else None, args.dry_run, args.force)
    except SystemExit:
        raise
    except (
        Exception
    ) as exc:  # a clear message instead of a traceback for the usual mistakes (server down, wrong password)
        print(f"Migration failed, nothing was changed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        ("DRY RUN - nothing written.\n" if r["dry_run"] else "Done.\n")
        + f"  users:    {r['users']}\n  sessions: {r['sessions']} (skipped {r['skipped_sessions']})\n  history:  {r['history']} (skipped {r['skipped_history']})\n"
        f"  scans:    {r['scans_found']} found, {len(r['scans_missing'])} missing"
    )
    if r["scans_missing"]:
        shown = ", ".join(f"#{i}" for i in r["scans_missing"][:15]) + (" ..." if len(r["scans_missing"]) > 15 else "")
        print(
            f"  history rows whose picture was not found in {args.scans or accounts.SCANS} (fields kept, no picture): {shown}"
        )
    if "postgres_rows" in r:
        print("  PostgreSQL now holds: " + ", ".join(f"{k}={v}" for k, v in r["postgres_rows"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
