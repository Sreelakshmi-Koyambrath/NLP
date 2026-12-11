"""
store.py - Metadata store (SQLite).

Tables:
  documents : one row per file  (id, path, format, company, year, doc_type, dup info ...)
  chunks    : one row per chunk (id, doc_id, page, text)
  entities  : named entities per chunk
  relations : (subject, relation, object) triples with the source chunk

doc_id = SHA-1 hash of the file bytes. This gives us:
  - exact-duplicate detection for free (same bytes -> same id)
  - incremental ingestion: if the id is already stored, skip the file
"""

import hashlib
import sqlite3
from pathlib import Path

DB_PATH = Path("data/processed/store.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id         TEXT PRIMARY KEY,
    name           TEXT,
    path           TEXT,
    format         TEXT,
    company        TEXT,
    fiscal_year    TEXT,
    doc_type       TEXT,
    doc_type_score REAL,
    n_pages        INTEGER,
    n_chunks       INTEGER,
    near_dup_of    TEXT,
    dup_score      REAL,
    closest_doc    TEXT,
    closest_score  REAL,
    added_at       TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id  TEXT PRIMARY KEY,
    doc_id    TEXT REFERENCES documents(doc_id),
    chunk_no  INTEGER,
    page      INTEGER,
    text      TEXT
);
CREATE TABLE IF NOT EXISTS entities (
    chunk_id  TEXT REFERENCES chunks(chunk_id),
    text      TEXT,
    label     TEXT
);
CREATE TABLE IF NOT EXISTS relations (
    subject   TEXT,
    relation  TEXT,
    object    TEXT,
    chunk_id  TEXT REFERENCES chunks(chunk_id),
    sentence  TEXT
);
"""


def connect(db_path=DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    return con


def file_hash(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def doc_exists(con, doc_id):
    return con.execute("SELECT 1 FROM documents WHERE doc_id=?", (doc_id,)).fetchone() is not None


def add_document(con, meta, chunks, entities=(), relations=()):
    cols = ["doc_id", "name", "path", "format", "company", "fiscal_year", "doc_type",
            "doc_type_score", "n_pages", "n_chunks", "near_dup_of", "dup_score",
            "closest_doc", "closest_score"]
    meta = {**meta, "n_chunks": len(chunks)}
    con.execute(f"INSERT INTO documents ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                [meta.get(c) for c in cols])
    con.executemany(
        "INSERT INTO chunks (chunk_id, doc_id, chunk_no, page, text) VALUES (?,?,?,?,?)",
        [(c["chunk_id"], meta["doc_id"], c["chunk_no"], c["page"], c["text"]) for c in chunks],
    )
    con.executemany("INSERT INTO entities VALUES (?,?,?)", entities)
    con.executemany("INSERT INTO relations VALUES (?,?,?,?,?)", relations)
    con.commit()


def load_chunks(con, include_near_dups=False):
    """
    All chunks with their document metadata, for building retrieval indexes.
    Near-duplicate documents are left out by default: otherwise the same passage
    is returned twice (HTML + PDF copy) and wastes top-k slots.
    """
    sql = """
        SELECT c.chunk_id, c.text, c.page, c.chunk_no,
               d.name, d.company, d.fiscal_year, d.doc_type
        FROM chunks c JOIN documents d ON c.doc_id = d.doc_id
    """
    if not include_near_dups:
        sql += " WHERE d.near_dup_of IS NULL"
    sql += " ORDER BY d.name, c.chunk_no"
    cols = ["chunk_id", "text", "page", "chunk_no", "doc", "company", "fiscal_year", "doc_type"]
    return [dict(zip(cols, row)) for row in con.execute(sql)]
