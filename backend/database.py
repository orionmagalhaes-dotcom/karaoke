"""SQLite database initialization and connection helpers (WAL mode)."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator

from backend.config import DB_PATH, ensure_storage_dirs
from backend.textnorm import make_song_norm_key


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_connection() -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL mode and Row factory."""
    ensure_storage_dirs()
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=15000;")
    return conn


@contextmanager
def db_session() -> Iterator[sqlite3.Connection]:
    """Context manager yielding a SQLite connection that commits or rolls back."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    avatar_color TEXT NOT NULL DEFAULT '#ec4899',
    avatar_url TEXT DEFAULT '',
    bio TEXT DEFAULT '',
    xp INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS songs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lrclib_id INTEGER,
    deezer_id INTEGER,
    title TEXT NOT NULL,
    artist TEXT NOT NULL,
    album TEXT DEFAULT '',
    duration_sec REAL DEFAULT 0,
    cover_url TEXT DEFAULT '',
    synced_lyrics TEXT DEFAULT '',
    plain_lyrics TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'catalog',
    progress_pct INTEGER NOT NULL DEFAULT 0,
    status_msg TEXT DEFAULT '',
    source_type TEXT DEFAULT 'youtube',
    prep_mode TEXT DEFAULT '',
    youtube_id TEXT DEFAULT '',
    original_path TEXT DEFAULT '',
    instrumental_path TEXT DEFAULT '',
    vocals_path TEXT DEFAULT '',
    ref_features_path TEXT DEFAULT '',
    play_count INTEGER NOT NULL DEFAULT 0,
    popularity INTEGER NOT NULL DEFAULT 0,
    genre_tag TEXT NOT NULL DEFAULT '',
    norm_key TEXT DEFAULT '',
    preview_url TEXT DEFAULT '',
    lyrics_checked INTEGER NOT NULL DEFAULT 0,
    queue_priority INTEGER NOT NULL DEFAULT 0,
    fail_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_songs_status ON songs(status);
CREATE INDEX IF NOT EXISTS idx_songs_title_artist ON songs(title, artist);

CREATE TABLE IF NOT EXISTS performances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    song_id INTEGER NOT NULL,
    overall_score REAL NOT NULL,
    pitch_score REAL NOT NULL,
    rhythm_score REAL NOT NULL,
    energy_score REAL NOT NULL,
    lyrics_score REAL NOT NULL,
    start_sec REAL NOT NULL DEFAULT 0,
    end_sec REAL NOT NULL DEFAULT 0,
    transcript_text TEXT DEFAULT '',
    expected_lyrics_text TEXT DEFAULT '',
    raw_metrics_json TEXT DEFAULT '{}',
    feature_vector_json TEXT DEFAULT '[]',
    coaching_tips_json TEXT DEFAULT '[]',
    recording_path TEXT DEFAULT '',
    mix_path TEXT DEFAULT '',
    model_version INTEGER NOT NULL DEFAULT 1,
    is_public INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (song_id) REFERENCES songs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_perf_user ON performances(user_id);
CREATE INDEX IF NOT EXISTS idx_perf_song ON performances(song_id);
CREATE INDEX IF NOT EXISTS idx_perf_public ON performances(is_public, created_at DESC);

CREATE TABLE IF NOT EXISTS ml_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    performance_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    feature_vector_json TEXT NOT NULL,
    target_pitch REAL NOT NULL,
    target_rhythm REAL NOT NULL,
    target_energy REAL NOT NULL,
    target_lyrics REAL NOT NULL,
    target_overall REAL NOT NULL,
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (performance_id) REFERENCES performances(id) ON DELETE CASCADE,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS follows (
    follower_id INTEGER NOT NULL,
    following_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (follower_id, following_id),
    FOREIGN KEY (follower_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (following_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS likes (
    performance_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (performance_id, user_id),
    FOREIGN KEY (performance_id) REFERENCES performances(id) ON DELETE CASCADE,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    performance_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (performance_id) REFERENCES performances(id) ON DELETE CASCADE,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sender_id INTEGER NOT NULL,
    receiver_id INTEGER NOT NULL,
    content TEXT NOT NULL,
    performance_id INTEGER NULL,
    is_read INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (sender_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (receiver_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (performance_id) REFERENCES performances(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_msg_pair ON messages(sender_id, receiver_id, created_at);
"""


_MIGRATION_COLS = [
    ("deezer_id", "INTEGER"),
    ("popularity", "INTEGER NOT NULL DEFAULT 0"),
    ("genre_tag", "TEXT NOT NULL DEFAULT ''"),
    ("norm_key", "TEXT DEFAULT ''"),
    ("preview_url", "TEXT DEFAULT ''"),
    ("prep_mode", "TEXT DEFAULT ''"),
    ("lyrics_checked", "INTEGER NOT NULL DEFAULT 0"),
    ("queue_priority", "INTEGER NOT NULL DEFAULT 0"),
    ("fail_count", "INTEGER NOT NULL DEFAULT 0"),
]


def init_db() -> None:
    """Create database tables, run idempotent schema migrations, and build indexes."""
    with db_session() as conn:
        conn.executescript(SCHEMA_SQL)

        existing_cols = {
            r["name"] for r in conn.execute("PRAGMA table_info(songs)").fetchall()
        }
        for col_name, col_def in _MIGRATION_COLS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE songs ADD COLUMN {col_name} {col_def}")

        # Backfill norm_key, prep_mode, and popularity for legacy rows
        rows = conn.execute(
            "SELECT id, title, artist, source_type, status, prep_mode, popularity, genre_tag, norm_key "
            "FROM songs ORDER BY id ASC"
        ).fetchall()
        seen_keys: set[str] = {
            r["norm_key"] for r in rows if r["norm_key"]
        }
        for r in rows:
            nk = r["norm_key"] or ""
            if not nk:
                base_nk = make_song_norm_key(r["title"], r["artist"])
                nk = base_nk if base_nk not in seen_keys else f"{base_nk}#{r['id']}"
                seen_keys.add(nk)
                conn.execute("UPDATE songs SET norm_key = ? WHERE id = ?", (nk, r["id"]))

            if not r["prep_mode"] and r["status"] == "ready":
                pm = "synth" if r["source_type"] == "synth" else "mdx_ai"
                conn.execute("UPDATE songs SET prep_mode = ? WHERE id = ?", (pm, r["id"]))

            if int(r["popularity"] or 0) == 0:
                conn.execute(
                    "UPDATE songs SET popularity = ?, genre_tag = CASE WHEN genre_tag = '' THEN ? ELSE genre_tag END WHERE id = ?",
                    (950000 - int(r["id"]) * 100, "Clássicos Karaokê", r["id"]),
                )

        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_songs_norm_key ON songs(norm_key)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_songs_pop ON songs(popularity DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_songs_genre ON songs(genre_tag)")
