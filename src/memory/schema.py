from psycopg_pool import AsyncConnectionPool

MEMORY_SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS semantic_memories (
    id BIGSERIAL PRIMARY KEY,
    category TEXT NOT NULL,           -- e.g., 'preference', 'project', 'hardware', 'constraint'
    content TEXT NOT NULL,
    confidence REAL DEFAULT 0.8,
    is_active BOOLEAN DEFAULT TRUE,
    superseded_by BIGINT REFERENCES semantic_memories(id),
    embedding VECTOR(768) NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS episodic_memories (
    id BIGSERIAL PRIMARY KEY,
    thread_id TEXT NOT NULL,
    summary TEXT NOT NULL,
    decisions TEXT[] DEFAULT '{}',
    embedding VECTOR(768) NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_semantic_embedding
    ON semantic_memories USING hnsw (embedding vector_cosine_ops)
    WHERE is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_episodic_embedding
    ON episodic_memories USING hnsw (embedding vector_cosine_ops);
"""


async def init_memory_schema(pool: AsyncConnectionPool) -> None:
    async with pool.connection() as conn:
        await conn.execute(MEMORY_SCHEMA_SQL)