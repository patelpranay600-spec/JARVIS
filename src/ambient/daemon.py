import asyncio
import sys
from datetime import datetime
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from watchfiles import Change, awatch

from src.ambient.notify import send_toast
from src.core.db import get_checkpointer
from src.memory.store import MemoryStore

INBOX_DIR = Path.home() / "jarvis_workspace" / "inbox"
NOTES_DIR = Path.home() / "jarvis_notes"
TASKS_FILE = NOTES_DIR / "tasks.md"
BRIEF_FILE = NOTES_DIR / "daily-brief.md"

BRIEF_HOUR = 9  # 9:00 AM local time
BRIEF_MINUTE = 0

llm_lock = asyncio.Lock()


def _build_ambient_llm() -> ChatOllama:
    return ChatOllama(
        model="qwen3.5:9b",
        temperature=0.2,
        num_ctx=4096,
        reasoning=False,
        keep_alive=1800,
    )


async def generate_daily_brief(memory_store: MemoryStore, llm: ChatOllama) -> None:
    """Compile open tasks + recent episodes into a 3-bullet daily brief."""
    tasks_text = (
        TASKS_FILE.read_text(encoding="utf-8")
        if TASKS_FILE.exists()
        else "No tasks recorded."
    )
    episodes = await memory_store.list_episodes(limit=5)
    episodes_text = (
        "\n".join(f"- ({e['dt']}) {e['summary']}" for e in episodes)
        if episodes
        else "No recent episodes."
    )

    prompt = (
        f"## Open Tasks\n{tasks_text[:2000]}\n\n"
        f"## Recent Episodes\n{episodes_text[:2000]}\n\n"
        "Generate a concise daily engineering brief with:\n"
        "1. Top 3 priorities for today\n"
        "2. Any carry-over decisions or blockers\n"
        "3. One suggested first action."
    )

    async with llm_lock:
        response = await llm.ainvoke(
            [
                SystemMessage(content="You are JARVIS generating a concise morning brief."),
                HumanMessage(content=prompt),
            ]
        )

    today = datetime.now().strftime("%Y-%m-%d %H:%M")
    NOTES_DIR.mkdir(exist_ok=True)
    BRIEF_FILE.write_text(
        f"# JARVIS Daily Brief ({today})\n\n{response.content}\n",
        encoding="utf-8",
    )
    send_toast(
        "JARVIS Daily Brief Ready",
        f"Saved to {BRIEF_FILE.name}. Open ~/jarvis_notes/daily-brief.md to review.",
    )


async def scheduler_loop(memory_store: MemoryStore, llm: ChatOllama) -> None:
    """Trigger the daily brief once per day at BRIEF_HOUR:BRIEF_MINUTE."""
    last_run_date = None
    while True:
        now = datetime.now()
        if (
            now.hour == BRIEF_HOUR
            and now.minute == BRIEF_MINUTE
            and last_run_date != now.date()
        ):
            try:
                await generate_daily_brief(memory_store, llm)
                last_run_date = now.date()
            except Exception as exc:
                print(f"[SCHEDULER ERROR] {exc}")
        await asyncio.sleep(30)


async def inbox_watcher_loop(llm: ChatOllama) -> None:
    """Watch ~/jarvis_workspace/inbox for new text/code files and summarize them."""
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[AMBIENT] Watching inbox: {INBOX_DIR}")

    async for changes in awatch(INBOX_DIR, debounce=1500):
        for change_type, raw_path in changes:
            if change_type != Change.added:
                continue
            path = Path(raw_path)
            if not path.is_file() or path.suffix.lower() not in {".txt", ".md", ".py", ".log", ".json"}:
                continue

            try:
                content = path.read_text(encoding="utf-8", errors="ignore")[:4000]
                if not content.strip():
                    continue

                async with llm_lock:
                    resp = await llm.ainvoke(
                        [
                            SystemMessage(
                                content="Summarize this dropped file in 2 concise sentences and flag any errors or action items."
                            ),
                            HumanMessage(content=f"Filename: {path.name}\n\n{content}"),
                        ]
                    )

                summary_note = NOTES_DIR / f"inbox-{path.stem}.md"
                summary_note.write_text(
                    f"# Inbox Summary: {path.name}\n\n{resp.content}\n",
                    encoding="utf-8",
                )
                send_toast(f"JARVIS processed {path.name}", str(resp.content))
            except Exception as exc:
                print(f"[INBOX ERROR] {path.name}: {exc}")


async def main() -> None:
    pool, _ = await get_checkpointer()
    memory_store = MemoryStore(pool)
    llm = _build_ambient_llm()

    print("[AMBIENT] JARVIS Phase 4 daemon online.")
    try:
        await asyncio.gather(
            scheduler_loop(memory_store, llm),
            inbox_watcher_loop(llm),
        )
    finally:
        await pool.close()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())