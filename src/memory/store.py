from langchain_ollama import OllamaEmbeddings
from psycopg_pool import AsyncConnectionPool


def _to_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


class MemoryStore:
    def __init__(self, pool: AsyncConnectionPool, embed_model: str = "nomic-embed-text"):
        self.pool = pool
        self.embeddings = OllamaEmbeddings(
            model=embed_model,
            num_gpu=0,
            keep_alive=1800,
        )
    async def embed(self, text: str) -> str:
        vec = await self.embeddings.aembed_query(text)
        return _to_pgvector(vec)

    async def upsert_semantic_fact(
        self,
        category: str,
        content: str,
        confidence: float = 0.85,
        similarity_threshold: float = 0.88,
    ) -> int:
        """Insert a fact, superseding any highly similar active fact to prevent memory rot."""
        vec_str = await self.embed(content)

        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                # Check for an existing near-duplicate or conflicting active fact
                await cur.execute(
                    """
                    SELECT id, 1 - (embedding <=> %s::vector) AS sim
                    FROM semantic_memories
                    WHERE is_active = TRUE
                    ORDER BY embedding <=> %s::vector
                    LIMIT 1;
                    """,
                    (vec_str, vec_str),
                )
                match = await cur.fetchone()

                await cur.execute(
                    """
                    INSERT INTO semantic_memories (category, content, confidence, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    RETURNING id;
                    """,
                    (category, content, confidence, vec_str),
                )
                new_id = (await cur.fetchone())["id"]

                # Supersede old fact if it exceeds the similarity threshold
                if match and match["sim"] >= similarity_threshold:
                    await cur.execute(
                        """
                        UPDATE semantic_memories
                        SET is_active = FALSE, superseded_by = %s, updated_at = NOW()
                        WHERE id = %s;
                        """,
                        (new_id, match["id"]),
                    )
                return new_id

    async def add_episode(
        self, thread_id: str, summary: str, decisions: list[str]
    ) -> int:
        vec_str = await self.embed(summary)
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO episodic_memories (thread_id, summary, decisions, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    RETURNING id;
                    """,
                    (thread_id, summary, decisions, vec_str),
                )
                return (await cur.fetchone())["id"]

    async def retrieve_context(
        self, query: str, semantic_k: int = 5, episodic_k: int = 3
    ) -> str:
        """Retrieve relevant active facts and past episodes for Working Memory."""
        vec_str = await self.embed(query)

        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT category, content
                    FROM semantic_memories
                    WHERE is_active = TRUE
                      AND (1 - (embedding <=> %s::vector)) > 0.35
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (vec_str, vec_str, semantic_k),
                )
                facts = await cur.fetchall()

                await cur.execute(
                    """
                    SELECT summary, created_at::date AS dt
                    FROM episodic_memories
                    WHERE (1 - (embedding <=> %s::vector)) > 0.35
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (vec_str, vec_str, episodic_k),
                )
                episodes = await cur.fetchall()

        if not facts and not episodes:
            return ""

        sections = ["## Retrieved Long-Term Memory"]
        if facts:
            sections.append("### Known Facts & Preferences")
            sections.extend(f"- [{f['category']}] {f['content']}" for f in facts)
        if episodes:
            sections.append("### Relevant Past Episodes")
            sections.extend(f"- ({e['dt']}) {e['summary']}" for e in episodes)
        return "\n".join(sections)

    async def list_active_memories(self, limit: int = 25) -> list[dict]:
        """Return the most recent active semantic memories."""
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, category, content, confidence, created_at::date AS dt
                    FROM semantic_memories
                    WHERE is_active = TRUE
                    ORDER BY id DESC
                    LIMIT %s;
                    """,
                    (limit,),
                )
                return await cur.fetchall()

    async def deactivate_memory(self, memory_id: int) -> bool:
        """Soft-delete a semantic memory by ID. Returns True if a row was updated."""
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE semantic_memories
                    SET is_active = FALSE, updated_at = NOW()
                    WHERE id = %s AND is_active = TRUE
                    RETURNING id;
                    """,
                    (memory_id,),
                )
                return (await cur.fetchone()) is not None
            
    async def list_episodes(self, limit: int = 15) -> list[dict]:
        """Return the most recent episodic summaries and decisions."""
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, thread_id, summary, decisions, created_at::date AS dt
                    FROM episodic_memories
                    ORDER BY id DESC
                    LIMIT %s;
                    """,
                    (limit,),
                )
                return await cur.fetchall()