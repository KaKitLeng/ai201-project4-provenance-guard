"""
Audit log storage for Provenance Guard (SQLite).

All DB logic lives here so SQL never leaks into app.py. Per planning.md's Architecture,
every submission writes a structured row to this audit log. A SQLite table (rather than a
flat file) is used because the M5 appeal flow needs to look a submission up by content_id
and update its status — a natural fit for a row in a table.

Connection strategy: a fresh connection per call with row_factory = sqlite3.Row, so rows
convert cleanly to dicts and Flask's worker threads never share a single connection.
"""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone

DB_PATH = "provenance.db"


def _connect() -> sqlite3.Connection:
    """Open a fresh connection with the Row factory. The caller is responsible for closing."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    """True if `column` is present on `table` (used to make ALTER TABLE idempotent)."""
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(row["name"] == column for row in rows)


def init_db() -> None:
    """Create the audit table (if absent) and apply additive migrations. Safe on every startup."""
    with closing(_connect()) as conn, conn:
        # M3 base table. Schema is kept additive-friendly: M5 will add appeal columns the
        # same way. Future columns should be nullable / have defaults so each ALTER TABLE
        # stays a straightforward one-liner.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS submissions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                content_id  TEXT    NOT NULL,
                creator_id  TEXT    NOT NULL,
                timestamp   TEXT    NOT NULL,
                attribution TEXT    NOT NULL,
                confidence  REAL    NOT NULL,
                llm_score   REAL    NOT NULL,
                status      TEXT    NOT NULL
            )
            """
        )
        # M4 migration: add the Signal 2 style_score column. Nullable REAL — SQLite can't
        # ALTER ADD a NOT NULL column without a default, and pre-M4 rows have no style_score.
        # The existence check makes this idempotent (handles the already-added case).
        if not _column_exists(conn, "submissions", "style_score"):
            conn.execute("ALTER TABLE submissions ADD COLUMN style_score REAL")
        # M5 migration: appeal columns (nullable TEXT). Same idempotent existence-check as
        # the M4 column above, so re-running on startup never raises a duplicate-column
        # error and never disturbs existing rows. Pre-appeal rows simply keep these NULL.
        if not _column_exists(conn, "submissions", "appeal_reasoning"):
            conn.execute("ALTER TABLE submissions ADD COLUMN appeal_reasoning TEXT")
        if not _column_exists(conn, "submissions", "appeal_timestamp"):
            conn.execute("ALTER TABLE submissions ADD COLUMN appeal_timestamp TEXT")


def _utc_now_iso_ms() -> str:
    """ISO 8601 UTC timestamp with milliseconds and a 'Z' suffix, e.g. 2025-04-01T14:32:10.123Z."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def log_submission(entry: dict) -> None:
    """
    Insert one submission row.

    `entry` must contain: content_id, creator_id, attribution, confidence, llm_score,
    style_score, status. As of M4, `confidence` is the COMBINED score (not llm_score).
    The timestamp is stamped here at insert time (the /submit response does not carry one).
    """
    with closing(_connect()) as conn, conn:
        conn.execute(
            """
            INSERT INTO submissions
                (content_id, creator_id, timestamp, attribution, confidence, llm_score,
                 style_score, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry["content_id"],
                entry["creator_id"],
                _utc_now_iso_ms(),
                entry["attribution"],
                entry["confidence"],
                entry["llm_score"],
                entry["style_score"],
                entry["status"],
            ),
        )


def record_appeal(content_id: str, creator_reasoning: str) -> bool:
    """
    Record a creator's appeal against an existing submission, updating the row IN PLACE.

    Flips status from 'classified' to 'under_review' and stores the creator's reasoning plus
    an appeal timestamp BESIDE the original decision. The original attribution, confidence,
    llm_score, and style_score are deliberately left untouched, so a human reviewer sees both
    what the system decided and what the creator contested (planning.md section 4). There is
    no automated re-classification.

    Returns True if a row matched `content_id`, or False if none did (caller maps that to 404).
    """
    with closing(_connect()) as conn, conn:
        cursor = conn.execute(
            """
            UPDATE submissions
               SET status = 'under_review',
                   appeal_reasoning = ?,
                   appeal_timestamp = ?
             WHERE content_id = ?
            """,
            (creator_reasoning, _utc_now_iso_ms(), content_id),
        )
        # rowcount is 0 when no submission has this content_id -> signals "not found".
        return cursor.rowcount > 0


def get_log(limit: int = 50) -> list[dict]:
    """Return recent submission rows as dicts, most-recent-first (newest insertion first)."""
    with closing(_connect()) as conn, conn:
        rows = conn.execute(
            """
            SELECT content_id, creator_id, timestamp, attribution, confidence, llm_score,
                   style_score, status, appeal_reasoning, appeal_timestamp
            FROM submissions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
