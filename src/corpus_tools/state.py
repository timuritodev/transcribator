"""Журнал обработки в SQLite — источник правды для возобновления после остановки.

Каждая запись проходит стадии: discovered → audio_ready → asr_done → diarized → done.
Стадия фиксируется только после того, как её результат полностью записан на диск,
поэтому прерывание скрипта в любой момент безопасно: при следующем запуске работа
продолжится с последней завершённой стадии, а не с начала файла.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

STAGES = ("discovered", "audio_ready", "asr_done", "diarized", "done")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
    recording_id  TEXT PRIMARY KEY,
    content_key   TEXT NOT NULL UNIQUE,
    source_path   TEXT NOT NULL,
    source_kind   TEXT NOT NULL,
    folder_name   TEXT,
    recorded_at   TEXT,
    title_hint    TEXT,
    size_bytes    INTEGER,
    duration_sec  REAL,
    stage         TEXT NOT NULL DEFAULT 'discovered',
    status        TEXT NOT NULL DEFAULT 'pending',   -- pending | running | done | failed | skipped
    error         TEXT,
    attempts      INTEGER NOT NULL DEFAULT 0,
    out_dir       TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_recordings_status ON recordings(status);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, timeout=30)
        self.conn.row_factory = sqlite3.Row
        # WAL переживает жёсткое прерывание процесса без повреждения базы.
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self.conn:
            yield self.conn

    def add_candidate(self, candidate) -> bool:
        """Регистрирует запись. Возвращает False, если она уже была в журнале."""
        with self._tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO recordings (
                    recording_id, content_key, source_path, source_kind, folder_name,
                    recorded_at, title_hint, size_bytes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(content_key) DO UPDATE SET
                    source_path = excluded.source_path,
                    updated_at  = excluded.updated_at
                """,
                (
                    candidate.recording_id,
                    candidate.content_key,
                    str(candidate.path),
                    candidate.source_kind,
                    candidate.folder_name,
                    candidate.recorded_at,
                    candidate.title_hint,
                    candidate.size_bytes,
                    _now(),
                    _now(),
                ),
            )
            return cur.rowcount == 1 and cur.lastrowid is not None

    def pending(self, limit: int | None = None) -> list[sqlite3.Row]:
        sql = (
            "SELECT * FROM recordings WHERE status IN ('pending', 'running') "
            "ORDER BY recorded_at IS NULL, recorded_at, source_path"
        )
        if limit:
            sql += f" LIMIT {int(limit)}"
        return list(self.conn.execute(sql))

    def get(self, recording_id: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM recordings WHERE recording_id = ?", (recording_id,)
        ).fetchone()

    def update(self, recording_id: str, **fields) -> None:
        if not fields:
            return
        fields["updated_at"] = _now()
        assignments = ", ".join(f"{k} = ?" for k in fields)
        with self._tx() as conn:
            conn.execute(
                f"UPDATE recordings SET {assignments} WHERE recording_id = ?",
                (*fields.values(), recording_id),
            )

    def mark_running(self, recording_id: str) -> None:
        with self._tx() as conn:
            conn.execute(
                "UPDATE recordings SET status='running', attempts=attempts+1, error=NULL,"
                " updated_at=? WHERE recording_id=?",
                (_now(), recording_id),
            )

    def mark_failed(self, recording_id: str, error: str) -> None:
        self.update(recording_id, status="failed", error=error[:2000])

    def reset_failed(self) -> int:
        """Возвращает упавшие записи в очередь, сохраняя уже пройденные стадии."""
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE recordings SET status='pending', error=NULL, updated_at=?"
                " WHERE status='failed'",
                (_now(),),
            )
            return cur.rowcount

    def stats(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT status, COUNT(*) AS n FROM recordings GROUP BY status"
        ).fetchall()
        return {row["status"]: row["n"] for row in rows}

    def all_rows(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM recordings ORDER BY recorded_at, source_path"))
