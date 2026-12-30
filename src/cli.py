import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import re
import selectors
import sys

from langchain_core.messages import HumanMessage
from langgraph.types import Command
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from src.ambient.daemon import BRIEF_FILE, _build_ambient_llm, generate_daily_brief
from src.core.db import get_checkpointer
from src.core.graph import TIER_1_TOOLS, build_jarvis_graph
from src.memory.schema import init_memory_schema
from src.memory.store import MemoryStore
from src.memory.worker import extract_and_store_memories
from src.utils.hud_state import set_hud_state
from src.voice.mute_state import is_hard_muted, is_stage_speaking
from src.voice.tts import StreamingSpeaker

console = Console()
TASKS_FILE = Path.home() / "jarvis_notes" / "tasks.md"
TASK_LINE_RE = re.compile(r"^- \[([ xX])\] \[(\d+)\] (.+)$")


async def handle_slash_command(
    raw: str,
    graph,
    memory_store: MemoryStore,
    tools: list,
    current_thread: str,
    current_mode: str,
) -> tuple[str, str]:
    """Process local slash commands and return (thread_id, mode)."""
    parts = raw.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "/help":
        console.print(
            Panel(
                "/brainstorm            Switch to DeepSeek-R1-8B (read-only memory, no tools)\n"
                "/exec                  Switch to Qwen 3.5 9B (MCP tools enabled)\n"
                "/speak [on|off]        Toggle spoken TTS output in text CLI mode\n"
                "/commit [n]            Extract & save memories from the last n messages (default 10)\n"
                "/brief                 Generate and display today's daily brief on demand\n"
                "/memory                List active semantic memories in pgvector\n"
                "/episodes              List recent episodic summaries and decisions\n"
                "/tasks [open|done|all] View tasks from ~/jarvis_notes/tasks.md\n"
                "/forget <id>           Soft-delete a semantic memory by ID\n"
                "/tools                 List all loaded MCP tools and their approval tiers\n"
                "/autopilot [on|off]    Enable or disable automatic Tier 1 desktop-tool approval\n"
                "/new [name]            Start or switch to a fresh conversation thread\n"
                "exit | quit            Shut down JARVIS",
                title="[bold magenta]Commands[/bold magenta]",
                border_style="magenta",
            )
        )
        return current_thread, current_mode

    if cmd == "/brainstorm":
        console.print(
            "[bold magenta]Switched to BRAINSTORM mode[/bold magenta] "
            "[dim](DeepSeek-R1-8B | read-only memory | tools disabled)[/dim]"
        )
        return current_thread, "brainstorm"

    if cmd == "/exec":
        console.print(
            "[bold cyan]Switched to EXEC mode[/bold cyan] "
            "[dim](Qwen 3.5 9B | MCP tools enabled)[/dim]"
        )
        return current_thread, "exec"

    if cmd == "/tools":
        if not tools:
            console.print("[dim]No MCP tools loaded.[/dim]")
            return current_thread, current_mode

        table = Table(title=f"Loaded MCP Tools ({len(tools)})", show_lines=True)
        table.add_column("Tool", style="bold cyan", width=22)
        table.add_column("Tier", width=16)
        table.add_column("Description", style="white")

        for tool in sorted(tools, key=lambda t: (t.name in TIER_1_TOOLS, t.name)):
            is_t1 = tool.name in TIER_1_TOOLS
            tier_badge = (
                "[yellow]Tier 1 (Approval)[/yellow]"
                if is_t1
                else "[green]Tier 0 (Auto)[/green]"
            )
            desc = (tool.description or "—").strip().splitlines()[0]
            table.add_row(tool.name, tier_badge, desc[:100])

        console.print(table)
        return current_thread, current_mode

    if cmd == "/commit":
        window = int(arg) if arg.isdigit() and int(arg) > 0 else 10
        config = {"configurable": {"thread_id": current_thread}}
        state = await graph.aget_state(config)
        messages = state.values.get("messages", []) if state.values else []

        if not messages:
            console.print("[dim]Nothing to commit on this thread yet.[/dim]")
            return current_thread, current_mode

        with console.status(
            f"[bold green]Extracting memories from last {min(window, len(messages))} messages...[/bold green]"
        ):
            facts_count, episode_saved = await extract_and_store_memories(
                memory_store,
                messages,
                current_thread,
                window=window,
                force_episode=True,
                verbose_errors=True,
            )

        if facts_count == 0 and not episode_saved:
            console.print("[dim]No durable facts or decisions found to persist.[/dim]")
        else:
            ep_text = "1 episode" if episode_saved else "0 episodes"
            console.print(
                f"[bold green]Committed {facts_count} semantic fact(s) and {ep_text} to pgvector.[/bold green]"
            )
        return current_thread, current_mode

    if cmd == "/brief":
        with console.status("[bold green]Generating daily brief...[/bold green]"):
            await generate_daily_brief(memory_store, _build_ambient_llm())

        if BRIEF_FILE.exists():
            console.print(
                Panel(
                    Markdown(BRIEF_FILE.read_text(encoding="utf-8")),
                    title="[bold green]JARVIS Daily Brief[/bold green]",
                    border_style="green",
                )
            )
        else:
            console.print("[yellow]Brief generated, but daily-brief.md was not found.[/yellow]")
        return current_thread, current_mode

    if cmd == "/memory":
        rows = await memory_store.list_active_memories()
        if not rows:
            console.print("[dim]No active semantic memories stored yet.[/dim]")
            return current_thread, current_mode

        table = Table(title="Active Semantic Memories", show_lines=True)
        table.add_column("ID", style="bold cyan", width=5)
        table.add_column("Category", style="green", width=12)
        table.add_column("Content", style="white")
        table.add_column("Date", style="dim", width=10)

        for r in rows:
            table.add_row(str(r["id"]), r["category"], r["content"], str(r["dt"]))
        console.print(table)
        return current_thread, current_mode

    if cmd in {"/episodes", "/episode"}:
        rows = await memory_store.list_episodes()
        if not rows:
            console.print("[dim]No episodic memories stored yet.[/dim]")
            return current_thread, current_mode

        table = Table(title="Recent Episodic Memories", show_lines=True)
        table.add_column("ID", style="bold cyan", width=4)
        table.add_column("Date", style="dim", width=10)
        table.add_column("Thread", style="magenta", width=14)
        table.add_column("Summary", style="white")
        table.add_column("Decisions", style="green")

        for r in rows:
            decisions = r["decisions"] or []
            decisions_text = "\n".join(f"• {d}" for d in decisions) if decisions else "—"
            table.add_row(
                str(r["id"]),
                str(r["dt"]),
                r["thread_id"],
                r["summary"],
                decisions_text,
            )
        console.print(table)
        return current_thread, current_mode

    if cmd == "/tasks":
        status_filter = (arg or "open").lower()
        if status_filter not in {"open", "done", "all"}:
            console.print("[yellow]Usage: /tasks [open|done|all][/yellow]")
            return current_thread, current_mode

        if not TASKS_FILE.exists():
            console.print("[dim]No tasks file found yet.[/dim]")
            return current_thread, current_mode

        table = Table(title=f"Tasks ({status_filter})", show_lines=False)
        table.add_column("ID", style="bold cyan", width=5)
        table.add_column("Status", width=8)
        table.add_column("Description", style="white")

        count = 0
        for line in TASKS_FILE.read_text(encoding="utf-8").splitlines():
            match = TASK_LINE_RE.match(line.strip())
            if not match:
                continue
            mark, task_id, desc = match.groups()
            is_done = mark.lower() == "x"
            if status_filter == "open" and is_done:
                continue
            if status_filter == "done" and not is_done:
                continue

            badge = "[green]done[/green]" if is_done else "[yellow]open[/yellow]"
            table.add_row(task_id, badge, desc)
            count += 1

        if count == 0:
            console.print(f"[dim]No {status_filter} tasks.[/dim]")
        else:
            console.print(table)
        return current_thread, current_mode

    if cmd == "/forget":
        if not arg.isdigit():
            console.print("[yellow]Usage: /forget <memory_id>[/yellow]")
            return current_thread, current_mode

        deleted = await memory_store.deactivate_memory(int(arg))
        if deleted:
            console.print(f"[green]Deactivated memory #{arg}.[/green]")
        else:
            console.print(f"[yellow]No active memory found with ID {arg}.[/yellow]")
        return current_thread, current_mode

    if cmd == "/new":
        new_thread = arg or f"jarvis-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        console.print(f"[bold green]Switched to thread:[/bold green] {new_thread}")
        return new_thread, current_mode

    console.print(f"[yellow]Unknown command '{cmd}'. Type /help for options.[/yellow]")
    return current_thread, current_mode


async def run_turn(
    graph,
    user_input: dict | Command,
    config: dict,
    mode: str = "exec",
    desktop_autopilot: bool = False,
    speak_enabled: bool = True,
):
    """Stream tokens live via astream_events, speak via StreamingSpeaker, and handle Tier 1 interrupts."""
    set_hud_state("thinking", detail="QWEN 3.5")
    current_input = user_input
    panel_title = (
        "[bold magenta]JARVIS [BRAINSTORM][/bold magenta]"
        if mode == "brainstorm"
        else "[bold cyan]JARVIS[/bold cyan]"
    )
    panel_border = "magenta" if mode == "brainstorm" else "cyan"
    received_text = False

    while True:
        buffer = ""
        live: Live | None = None
        shown_thinking = False
        speaker: StreamingSpeaker | None = (
            StreamingSpeaker()
            if speak_enabled and not is_hard_muted() and not is_stage_speaking()
            else None
        )

        try:
            async for event in graph.astream_events(
                current_input, config=config, version="v2"
            ):
                kind = event["event"]

                if kind == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    reasoning = (chunk.additional_kwargs or {}).get("reasoning_content")
                    token = chunk.content if isinstance(chunk.content, str) else ""

                    if reasoning and not shown_thinking and not buffer:
                        console.print("[dim]Thinking...[/dim]")
                        shown_thinking = True

                    if not token:
                        continue

                    received_text = True
                    if live is None:
                        console.print()
                        live = Live(
                            console=console,
                            refresh_per_second=12,
                            vertical_overflow="visible",
                        )
                        live.start()

                    buffer += token
                    live.update(
                        Panel(
                            Markdown(buffer),
                            title=panel_title,
                            border_style=panel_border,
                        )
                    )
                    if speaker and not is_hard_muted() and not is_stage_speaking():
                        speaker.feed(token)

                elif kind == "on_chat_model_end":
                    if live is not None:
                        live.stop()
                        live = None
                        buffer = ""
                    output = event["data"].get("output")
                    meta = getattr(output, "response_metadata", {}) or {}
                    if meta.get("done_reason") == "length":
                        eval_cnt = meta.get("eval_count", "?")
                        console.print(
                            f"[bold yellow]⚠ Truncated at {eval_cnt} output tokens (done_reason=length).[/bold yellow]"
                        )

                elif kind == "on_tool_start":
                    if live is not None:
                        live.stop()
                        live = None
                        buffer = ""
                    set_hud_state("thinking", detail=event.get("name", "TOOL"))
                    console.print(f"[dim]⚙ Running tool: {event['name']}...[/dim]")

                elif kind == "on_tool_end":
                    if live is not None:
                        live.stop()
                        live = None
                        buffer = ""
                    console.print(f"[dim]✓ Executed tool: {event['name']}[/dim]")
        except KeyboardInterrupt:
            if speaker is not None:
                speaker.stop()
            raise
        finally:
            if live is not None:
                live.stop()
            if speaker is not None:
                await asyncio.to_thread(speaker.finish)
            set_hud_state("listening")

        # Check if the graph paused at a Tier 1 interrupt()
        state = await graph.aget_state(config)
        if not state.tasks or not state.tasks[0].interrupts:
            break

        payload = state.tasks[0].interrupts[0].value
        console.print(
            Panel(
                json.dumps(payload["tool_calls"], indent=2),
                title="[bold yellow]⚠ TIER 1 APPROVAL REQUIRED[/bold yellow]",
                border_style="yellow",
            )
        )
        tool_names = [tc["name"] for tc in payload["tool_calls"]]
        if desktop_autopilot and tool_names and all(name.startswith("desktop_") for name in tool_names):
            console.print(f"[bold green]⚡ Autopilot running:[/bold green] {', '.join(tool_names)}")
            current_input = Command(resume="approve")
            set_hud_state("thinking", detail="QWEN 3.5")
            continue

        choice = Prompt.ask(
            "[bold yellow]Approve execution?[/bold yellow]",
            choices=["y", "n"],
            default="n",
        )
        current_input = Command(resume="approve" if choice == "y" else "reject")
        set_hud_state("thinking", detail="QWEN 3.5")

    if not received_text:
        console.print(
            "[yellow]⚠ Model returned an empty response (likely context limit). Try /new.[/yellow]"
        )


async def main():
    console.print("[bold green]Booting JARVIS...[/bold green]")
    pool, checkpointer = await get_checkpointer()
    await init_memory_schema(pool)
    memory_store = MemoryStore(pool)
    graph, tools = await build_jarvis_graph(checkpointer, memory_store)

    thread_id = "jarvis-main"
    mode = "exec"
    desktop_autopilot = False
    speak_enabled = os.getenv("JARVIS_CLI_SPEAK", "true").lower() in ("1", "true", "yes")

    voice_state = "ON" if speak_enabled else "OFF"
    console.print(
        f"[dim]Connected to Postgres. Voice output: {voice_state} (/speak to toggle). "
        "Type /help for commands or 'exit' to quit.[/dim]\n"
    )

    try:
        while True:
            mode_badge = (
                "[magenta]brainstorm[/magenta]"
                if mode == "brainstorm"
                else "[cyan]exec[/cyan]"
            )
            user_text = Prompt.ask(
                f"[bold white]You[/bold white] [dim]({thread_id} |[/dim] {mode_badge}[dim])[/dim]"
            ).strip()

            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                break

            lowered_text = user_text.lower()
            if lowered_text in ("/speak", "/speak on", "/speak off"):
                if lowered_text == "/speak on":
                    speak_enabled = True
                elif lowered_text == "/speak off":
                    speak_enabled = False
                else:
                    speak_enabled = not speak_enabled
                state_label = "ON" if speak_enabled else "OFF"
                console.print(f"[bold cyan]🔊 CLI voice output: {state_label}[/bold cyan]")
                continue

            if lowered_text in (
                "/autopilot",
                "/autopilot on",
                "jarvis, enable autopilot.",
                "enable autopilot",
            ):
                desktop_autopilot = True
                console.print(
                    "[bold green]⚡ Desktop Autopilot ON[/bold green] (desktop_* tools will execute without focus-stealing prompts)"
                )
                continue
            if lowered_text in ("/autopilot off", "disable autopilot"):
                desktop_autopilot = False
                console.print(
                    "[yellow]Desktop Autopilot OFF[/yellow] (Tier 1 prompts restored)"
                )
                continue

            if user_text.startswith("/"):
                thread_id, mode = await handle_slash_command(
                    user_text, graph, memory_store, tools, thread_id, mode
                )
                continue

            config = {
                "configurable": {"thread_id": thread_id},
                "recursion_limit": 15,
            }
            await run_turn(
                graph,
                {"messages": [HumanMessage(content=user_text)], "mode": mode},
                config,
                mode=mode,
                desktop_autopilot=desktop_autopilot,
                speak_enabled=speak_enabled,
            )

            # Background memory extraction in exec mode only to avoid VRAM model-swap thrashing
            if mode == "exec":
                state = await graph.aget_state(config)
                if state.values and "messages" in state.values:
                    asyncio.create_task(
                        extract_and_store_memories(
                            memory_store, state.values["messages"], thread_id
                        )
                    )
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        await pool.close()
        console.print("[dim]Shutdown complete.[/dim]")


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.run(
            main(),
            loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
        )
    else:
        asyncio.run(main())
