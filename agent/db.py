"""Database helpers: create tables, save a lead, search saved text by meaning."""
import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

load_dotenv()  # reads .env so DATABASE_URL is available

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://localhost/leads")


def get_connection() -> psycopg.Connection:
    """Open a connection and teach it how to handle pgvector's `vector` type."""
    # The extension must exist BEFORE we register the vector type, so we
    # create it on a plain connection first.
    with psycopg.connect(DATABASE_URL, autocommit=True) as setup:
        setup.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn = psycopg.connect(DATABASE_URL)
    register_vector(conn)
    return conn


def init_db() -> None:
    """Create the tables if they don't exist. Safe to run many times."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS leads (
                id         SERIAL PRIMARY KEY,
                company    TEXT UNIQUE NOT NULL,   -- one row per company
                profile    JSONB NOT NULL,         -- the whole lead profile
                created_at TIMESTAMPTZ DEFAULT now()
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS lead_chunks (
                id        SERIAL PRIMARY KEY,
                lead_id   INT REFERENCES leads(id) ON DELETE CASCADE,
                content   TEXT NOT NULL,           -- the text piece
                source    TEXT,                    -- URL it came from
                embedding vector(384)              -- its meaning as 384 numbers
            )
            """
        )
        # The "map of neighbourhoods" that makes similarity search fast.
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS lead_chunks_embedding_idx
            ON lead_chunks USING hnsw (embedding vector_cosine_ops)
            """
        )
    print("Database ready: tables 'leads' and 'lead_chunks' exist.")


def save_lead(company: str, profile: dict, chunks: list[tuple[str, str, list[float]]]) -> int:
    """Save (or update) a company and its searchable chunks. Returns the lead id.

    chunks is a list of (content, source, embedding) tuples.
    """
    with get_connection() as conn:
        # "Upsert": insert a new company, or update it if it already exists.
        # This is why researching the same company twice makes no duplicates.
        lead_id = conn.execute(
            """
            INSERT INTO leads (company, profile) VALUES (%s, %s)
            ON CONFLICT (company) DO UPDATE SET profile = EXCLUDED.profile, created_at = now()
            RETURNING id
            """,
            (company, Jsonb(profile)),
        ).fetchone()[0]

        # Replace the old chunks with the fresh ones.
        conn.execute("DELETE FROM lead_chunks WHERE lead_id = %s", (lead_id,))
        for content, source, embedding in chunks:
            conn.execute(
                "INSERT INTO lead_chunks (lead_id, content, source, embedding) VALUES (%s, %s, %s, %s)",
                (lead_id, content, source, embedding),
            )
    return lead_id


def search_chunks(company: str, query_vector: list[float], k: int = 5) -> list[dict]:
    """Find the k saved chunks closest in meaning to query_vector."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT c.content, c.source, c.embedding <=> %s::vector AS distance
            FROM lead_chunks c JOIN leads l ON l.id = c.lead_id
            WHERE l.company ILIKE %s
            ORDER BY distance   -- smallest distance = most similar meaning
            LIMIT %s            -- keep only the top k
            """,
            (query_vector, company, k),
        ).fetchall()
    return [{"content": r[0], "source": r[1], "distance": r[2]} for r in rows]


if __name__ == "__main__":
    init_db()
