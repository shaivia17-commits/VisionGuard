"""SQLite persistence for detections and reviewed incidents."""
from __future__ import annotations
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def connect(path: str | Path = "visionguard.db") -> sqlite3.Connection:
    db = sqlite3.connect(str(path), check_same_thread=False, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS incidents (
        id INTEGER PRIMARY KEY AUTOINCREMENT, occurred_at TEXT NOT NULL,
        source TEXT NOT NULL, label TEXT NOT NULL, confidence REAL NOT NULL,
        zone TEXT NOT NULL, track_id INTEGER, status TEXT NOT NULL DEFAULT 'Experimental',
        notes TEXT NOT NULL DEFAULT '')""")
    db.commit()
    return db

def add_incident(db: sqlite3.Connection, *, source: str, label: str, confidence: float,
                 zone: str, track_id: int | None = None) -> int:
    cur = db.execute("INSERT INTO incidents(occurred_at,source,label,confidence,zone,track_id) VALUES(?,?,?,?,?,?)",
                     (datetime.now(timezone.utc).isoformat(timespec="seconds"), source,
                      label, float(confidence), zone, track_id))
    db.commit()
    return int(cur.lastrowid)

def list_incidents(db: sqlite3.Connection, limit: int = 1000) -> list[dict[str, Any]]:
    return [dict(r) for r in db.execute("SELECT * FROM incidents ORDER BY occurred_at DESC LIMIT ?", (limit,)).fetchall()]

def update_status(db: sqlite3.Connection, incident_id: int, status: str, notes: str = "") -> None:
    if status not in {"Experimental", "Verified", "Dismissed"}:
        raise ValueError("Unsupported incident status")
    db.execute("UPDATE incidents SET status=?, notes=? WHERE id=?", (status, notes[:1000], incident_id))
    db.commit()
