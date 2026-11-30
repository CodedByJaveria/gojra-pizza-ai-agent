"""Small SQLite persistence layer for sessions, orders, and call activity."""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


DB_PATH = Path(os.getenv("APP_DB_PATH", Path(__file__).parent / "pizza_assistant.sqlite3"))


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=20)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA busy_timeout=20000")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            payload TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            payload TEXT NOT NULL,
            status TEXT NOT NULL,
            source TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_orders_created ON orders(created_at DESC);
        CREATE TABLE IF NOT EXISTS calls (
            call_sid TEXT PRIMARY KEY,
            payload TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    return connection


@contextmanager
def _db():
    connection = _connect()
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def initialize_storage() -> None:
    """Create the database tables if this is the first app start."""
    with _db():
        pass


def load_session(session_id: str) -> dict[str, Any] | None:
    with _db() as db:
        row = db.execute("SELECT payload FROM sessions WHERE session_id=?", (session_id,)).fetchone()
    return json.loads(row["payload"]) if row else None


def save_session(session_id: str, state: dict[str, Any]) -> None:
    with _db() as db:
        db.execute(
            "INSERT INTO sessions(session_id,payload,updated_at) VALUES(?,?,?) "
            "ON CONFLICT(session_id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
            (session_id, json.dumps(state, ensure_ascii=False), _now()),
        )


def list_active_sessions(limit: int = 100) -> list[dict[str, Any]]:
    with _db() as db:
        rows = db.execute("SELECT session_id,payload FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
    result = []
    for row in rows:
        state = json.loads(row["payload"])
        if state.get("active"):
            result.append({"session_id": row["session_id"], "awaiting": state.get("awaiting_field") or "in progress", "order": state.get("order", {})})
    return result


def save_order_event(event: dict[str, Any]) -> dict[str, Any]:
    saved = dict(event)
    saved.setdefault("order_id", uuid4().hex[:8].upper())
    order_id = str(saved["order_id"])
    session_id = str(saved.get("session_id", "unknown"))
    status = str(saved.get("status", "Needs shop confirmation"))
    source = str(saved.get("source", "Website Assistant"))
    now = _now()
    with _db() as db:
        existing = db.execute("SELECT created_at FROM orders WHERE order_id=?", (order_id,)).fetchone()
        created_at = existing["created_at"] if existing else now
        db.execute(
            "INSERT INTO orders(order_id,session_id,payload,status,source,created_at,updated_at) VALUES(?,?,?,?,?,?,?) "
            "ON CONFLICT(order_id) DO UPDATE SET session_id=excluded.session_id,payload=excluded.payload,status=excluded.status,source=excluded.source,updated_at=excluded.updated_at",
            (order_id, session_id, json.dumps(saved, ensure_ascii=False), status, source, created_at, now),
        )
    return saved


def list_order_events(limit: int = 100) -> list[dict[str, Any]]:
    with _db() as db:
        rows = db.execute("SELECT payload FROM orders ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [json.loads(row["payload"]) for row in rows]


def update_order_status(order_id: str, status: str) -> dict[str, Any] | None:
    with _db() as db:
        row = db.execute("SELECT payload FROM orders WHERE order_id=?", (order_id,)).fetchone()
        if row is None:
            return None
        event = json.loads(row["payload"])
        event["status"] = status
        event["updated_at"] = _now()
        db.execute("UPDATE orders SET payload=?,status=?,updated_at=? WHERE order_id=?", (json.dumps(event, ensure_ascii=False), status, event["updated_at"], order_id))
    return event


def save_call_event(event: dict[str, Any]) -> None:
    call_sid = str(event.get("call_sid", "unknown"))
    with _db() as db:
        db.execute(
            "INSERT INTO calls(call_sid,payload,updated_at) VALUES(?,?,?) "
            "ON CONFLICT(call_sid) DO UPDATE SET payload=excluded.payload,updated_at=excluded.updated_at",
            (call_sid, json.dumps(event, ensure_ascii=False), _now()),
        )


def get_call_event(call_sid: str) -> dict[str, Any] | None:
    with _db() as db:
        row = db.execute("SELECT payload FROM calls WHERE call_sid=?", (call_sid,)).fetchone()
    return json.loads(row["payload"]) if row else None


def list_call_events(limit: int = 20) -> list[dict[str, Any]]:
    with _db() as db:
        rows = db.execute("SELECT payload FROM calls ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
    return [json.loads(row["payload"]) for row in rows]


def count_orders() -> int:
    with _db() as db:
        return int(db.execute("SELECT COUNT(*) AS count FROM orders").fetchone()["count"])
