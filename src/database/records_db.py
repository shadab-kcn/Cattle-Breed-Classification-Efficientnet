"""
Per-cow records database: identity profiles, face-embedding gallery, and
gait/behavior history. Backs the animal-centric monitoring loop --
identify a cow once, then log every subsequent reading against that
cow_id so the Cow Dashboard can show a longitudinal trend rather than an
isolated prediction.

SQLite (stdlib `sqlite3`) is used deliberately: this is a single-user,
local research app with no concurrent-write load, so there's nothing a
networked database would buy here. See settings.DB_PATH for the file
location -- the whole database is that one file, safe to copy, version,
or delete-and-reinit.
"""

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np

from src.config.settings import DB_PATH


# =========================================================
# CONNECTION
# =========================================================

@contextmanager
def _connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Creates all tables if they don't already exist. Safe to call on every app start."""
    with _connect() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS cows (
                cow_id          TEXT PRIMARY KEY,
                breed           TEXT,
                breed_confidence REAL,
                enrolled_date   TEXT NOT NULL,
                notes           TEXT
            );

            CREATE TABLE IF NOT EXISTS face_embeddings (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                cow_id        TEXT NOT NULL REFERENCES cows(cow_id) ON DELETE CASCADE,
                embedding     BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL,
                image_source  TEXT,
                created_at    TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS gait_history (
                id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                cow_id               TEXT NOT NULL REFERENCES cows(cow_id) ON DELETE CASCADE,
                timestamp            TEXT NOT NULL,
                gait_label           INTEGER,
                gait_confidence      REAL,
                lameness_label       TEXT,
                lameness_confidence  REAL,
                source_file          TEXT
            );

            CREATE TABLE IF NOT EXISTS behavior_history (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                cow_id       TEXT NOT NULL REFERENCES cows(cow_id) ON DELETE CASCADE,
                timestamp    TEXT NOT NULL,
                behavior_label TEXT,
                confidence   REAL,
                model_used   TEXT,
                source_file  TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_face_embeddings_cow ON face_embeddings(cow_id);
            CREATE INDEX IF NOT EXISTS idx_gait_history_cow ON gait_history(cow_id);
            CREATE INDEX IF NOT EXISTS idx_behavior_history_cow ON behavior_history(cow_id);
        """)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# =========================================================
# COW PROFILE
# =========================================================

def cow_exists(cow_id: str) -> bool:
    with _connect() as conn:
        row = conn.execute("SELECT 1 FROM cows WHERE cow_id = ?", (cow_id,)).fetchone()
        return row is not None


def enroll_cow(cow_id: str, breed: str = None, breed_confidence: float = None, notes: str = None):
    """Creates a new cow profile. Raises sqlite3.IntegrityError if cow_id already exists --
    callers should check cow_exists() first for a friendlier error message."""
    with _connect() as conn:
        conn.execute(
            "INSERT INTO cows (cow_id, breed, breed_confidence, enrolled_date, notes) "
            "VALUES (?, ?, ?, ?, ?)",
            (cow_id, breed, breed_confidence, _now_iso(), notes),
        )


def get_all_cows() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM cows ORDER BY cow_id").fetchall()
        return [dict(r) for r in rows]


def get_full_cow_record(cow_id: str) -> dict:
    """Returns {'profile': {...}, 'gait_history': [...], 'behavior_history': [...]},
    each history list ordered oldest -> newest."""
    with _connect() as conn:
        profile_row = conn.execute("SELECT * FROM cows WHERE cow_id = ?", (cow_id,)).fetchone()
        if profile_row is None:
            raise ValueError(f"No cow enrolled with id '{cow_id}'")

        gait_rows = conn.execute(
            "SELECT * FROM gait_history WHERE cow_id = ? ORDER BY timestamp ASC", (cow_id,)
        ).fetchall()
        behavior_rows = conn.execute(
            "SELECT * FROM behavior_history WHERE cow_id = ? ORDER BY timestamp ASC", (cow_id,)
        ).fetchall()

        return {
            "profile": dict(profile_row),
            "gait_history": [dict(r) for r in gait_rows],
            "behavior_history": [dict(r) for r in behavior_rows],
        }


# =========================================================
# FACE EMBEDDING GALLERY
# =========================================================

def add_face_embedding(cow_id: str, embedding: np.ndarray, image_source: str = None):
    embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
    with _connect() as conn:
        conn.execute(
            "INSERT INTO face_embeddings (cow_id, embedding, embedding_dim, image_source, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (cow_id, embedding.tobytes(), embedding.shape[0], image_source, _now_iso()),
        )


def get_face_gallery() -> list[tuple[str, np.ndarray]]:
    """Returns every stored (cow_id, embedding) pair. Used for nearest-neighbor
    identification -- fine to load in full at this scale (dozens of cows,
    a handful of enrollment images each)."""
    with _connect() as conn:
        rows = conn.execute("SELECT cow_id, embedding, embedding_dim FROM face_embeddings").fetchall()
        return [
            (r["cow_id"], np.frombuffer(r["embedding"], dtype=np.float32).reshape(r["embedding_dim"]))
            for r in rows
        ]


def find_closest_cow(query_embedding: np.ndarray) -> tuple[str | None, float]:
    """Cosine-similarity nearest neighbor over the full gallery. Returns
    (best_cow_id, best_similarity); (None, 0.0) if the gallery is empty.
    Thresholding against FACE_ID_SIMILARITY_THRESHOLD happens in the caller
    (FacialRecognitionPipeline), not here, so this stays a pure lookup."""
    gallery = get_face_gallery()
    if not gallery:
        return None, 0.0

    query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    query = query / (np.linalg.norm(query) + 1e-8)

    best_cow_id, best_sim = None, -1.0
    for cow_id, emb in gallery:
        emb_norm = emb / (np.linalg.norm(emb) + 1e-8)
        sim = float(np.dot(query, emb_norm))
        if sim > best_sim:
            best_cow_id, best_sim = cow_id, sim

    return best_cow_id, best_sim


def find_closest_cow_with_embedding(query_embedding: np.ndarray) -> tuple[str | None, float, np.ndarray | None]:
    """Same nearest-neighbor lookup as find_closest_cow(), but also returns
    the matched gallery embedding itself -- needed by
    facial_recognition.gradcam.explain_identity_match() to backprop
    similarity-to-match rather than a classifier logit. Returns
    (best_cow_id, best_similarity, best_embedding); (None, 0.0, None) if
    the gallery is empty. find_closest_cow() is left as-is (unused third
    value would be dead weight for its existing callers)."""
    gallery = get_face_gallery()
    if not gallery:
        return None, 0.0, None

    query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    query = query / (np.linalg.norm(query) + 1e-8)

    best_cow_id, best_sim, best_emb = None, -1.0, None
    for cow_id, emb in gallery:
        emb_norm = emb / (np.linalg.norm(emb) + 1e-8)
        sim = float(np.dot(query, emb_norm))
        if sim > best_sim:
            best_cow_id, best_sim, best_emb = cow_id, sim, emb

    return best_cow_id, best_sim, best_emb


# =========================================================
# GAIT / LAMENESS HISTORY
# =========================================================

def log_gait_reading(
    cow_id: str,
    lameness_label: str,
    lameness_confidence: float,
    gait_label: int = None,
    gait_confidence: float = None,
    source_file: str = None,
):
    with _connect() as conn:
        conn.execute(
            "INSERT INTO gait_history "
            "(cow_id, timestamp, gait_label, gait_confidence, lameness_label, lameness_confidence, source_file) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (cow_id, _now_iso(), gait_label, gait_confidence, lameness_label, lameness_confidence, source_file),
        )


# =========================================================
# BEHAVIOR HISTORY
# =========================================================

def log_behavior_reading(
    cow_id: str,
    behavior_label: str,
    confidence: float,
    model_used: str = None,
    source_file: str = None,
):
    with _connect() as conn:
        conn.execute(
            "INSERT INTO behavior_history (cow_id, timestamp, behavior_label, confidence, model_used, source_file) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (cow_id, _now_iso(), behavior_label, confidence, model_used, source_file),
        )
