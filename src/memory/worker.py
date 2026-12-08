import re
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from src.memory.store import MemoryStore

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class ExtractedFact(BaseModel):
    category: str = Field(
        description="One of: preference, project, hardware, constraint, contact"
    )
    content: str = Field(description="Concise, standalone factual statement.")
    confidence: float = Field(ge=0.0, le=1.0, default=0.85)


class MemoryExtractionResult(BaseModel):
    facts: list[ExtractedFact] = Field(
        default_factory=list,
        description="Durable facts about the user, system, or project worth remembering.",
    )
    episode_summary: str | None = Field(
        default=None,
        description="1-sentence summary if a meaningful decision or milestone occurred; otherwise null.",
    )
    decisions: list[str] = Field(
        default_factory=list,
        description="Concrete technical or workflow decisions made in this exchange.",
    )


EXTRACTION_PROMPT = """You are a background memory extractor for JARVIS.
Analyze the conversation snippet and extract ONLY durable, high-signal facts
(user preferences, hardware specs, project architecture, constraints) and
major decisions. Ignore small talk, transient errors, or trivial file reads.
Return empty lists if nothing is worth persisting."""


def _clean_text(text: str) -> str:
    return THINK_RE.sub("", text).strip()


async def extract_and_store_memories(
    store: MemoryStore,
    recent_messages: list[BaseMessage],
    thread_id: str,
    model: str = "qwen3.5:9b",
    window: int = 4,
    force_episode: bool = False,
    verbose_errors: bool = False,
) -> tuple[int, bool]:
    """Distill semantic and episodic memory. Returns (facts_count, episode_saved)."""
    transcript_lines = []
    total_chars = 0
    max_total_chars = 6000  # Keeps input safely inside num_ctx=4096

    for msg in reversed(recent_messages[-window:]):
        if msg.content and isinstance(msg.content, str):
            cleaned = _clean_text(msg.content)
            if not cleaned:
                continue
            role = msg.__class__.__name__.replace("Message", "")
            snippet = f"{role}: {cleaned[:1200]}"
            if total_chars + len(snippet) > max_total_chars:
                break
            transcript_lines.append(snippet)
            total_chars += len(snippet)

    if not transcript_lines:
        return 0, False

    transcript_lines.reverse()

    prompt = EXTRACTION_PROMPT
    if force_episode:
        prompt += (
            "\n\nThis is a manual /commit request. ALWAYS provide a concise 1-sentence "
            "episode_summary capturing what was discussed, plus any concrete decisions."
        )

    extractor = ChatOllama(
        model=model,
        temperature=0.0,
        num_ctx=4096,
        reasoning=False,
        keep_alive=1800,
    ).with_structured_output(MemoryExtractionResult)

    try:
        result: MemoryExtractionResult = await extractor.ainvoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(content="\n".join(transcript_lines)),
            ]
        )

        for fact in result.facts:
            await store.upsert_semantic_fact(
                category=fact.category,
                content=fact.content,
                confidence=fact.confidence,
            )

        episode_saved = False
        if result.episode_summary:
            await store.add_episode(
                thread_id=thread_id,
                summary=result.episode_summary,
                decisions=result.decisions,
            )
            episode_saved = True

        return len(result.facts), episode_saved
    except Exception as exc:
        if verbose_errors:
            print(f"[MEMORY EXTRACTOR ERROR] {type(exc).__name__}: {exc}")
        return 0, False