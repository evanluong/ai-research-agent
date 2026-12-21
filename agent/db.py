"""Database helpers: create tables, save a lead, search saved text by meaning."""
import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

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


if __name__ == "__main__":
    init_db()
