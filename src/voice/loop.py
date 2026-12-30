import asyncio
import os
import re
import selectors
import sys
import threading
import traceback

from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from rich.console import Console
from datetime import datetime
from src.core.db import get_checkpointer
from src.core.graph import build_jarvis_graph
from src.memory.schema import init_memory_schema
from src.memory.store import MemoryStore
from src.memory.worker import extract_and_store_memories
from src.voice.mute_state import is_hard_muted, is_stage_speaking
from src.voice.stt import listen_and_transcribe
from src.voice.tts import StreamingSpeaker, speak
import ctypes
import subprocess, sys
import psutil
from src.utils.hud_state import set_hud_state

def _ensure_hud_running() -> None:
    for proc in psutil.process_iter(["cmdline"]):
        cmd = " ".join(proc.info.get("cmdline") or [])
        if "src.ui.arc_hud" in cmd:
            return
    subprocess.Popen(
        [sys.executable, "-m", "src.ui.arc_hud"],
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )



console = Console()

REQUIRE_WAKE_WORD = False
WAKE_WORD_ONLY = os.getenv("JARVIS_WAKE_WORD_ONLY", "false").lower() in ("1", "true", "yes")

_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097F]")
_VOICE_MUTEX_HANDLE = None
_MUTE_PHRASES = (
    "jarvis mute", "mute yourself", "go to sleep", "jarvis sleep",
    "stop listening for now", "chup ho jao", "म्यूट हो जाओ", "जार्विस म्यूट",
)
_UNMUTE_PHRASES = (
    "unmute", "jarvis unmute", "unmute yourself", "wake up", "jarvis wake up",
    "jarvis listen", "start listening", "उठो जार्विस", "सुनो जार्विस",
    "वेक अप", "अनम्यूट", "जार्विस वेक अप", "जार्विस अनम्यूट",
)
_SLEEP_WHISPER_PROMPT = "Jarvis wake up, unmute, उठो जार्विस, अनम्यूट"

_BILINGUAL_WHISPER_PROMPT = (
    "Jarvis, mixed English and Hindi conversation. "
    "Summarize, explain, search, gold price, code, in Hindi, हिंदी में बताओ।"
)

def _normalize_command(text: str) -> str:
    return " ".join(_PUNCT_RE.sub(" ", text.lower()).split())


def _acquire_single_instance_lock() -> bool:
    """Prevent two jarvis --voice instances from running and speaking at the same time."""
    global _VOICE_MUTEX_HANDLE
    if sys.platform != "win32":
        return True
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.CreateMutexW(None, False, "Local\\JARVIS_VoiceLoop_SingleInstance")
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        if handle:
            kernel32.CloseHandle(handle)
        return False
    _VOICE_MUTEX_HANDLE = handle
    return True

async def run_voice_turn(
    graph,
    user_input: dict | Command,
    config: dict,
    stop_event: threading.Event,
    desktop_autopilot: bool = False,
) -> None:
    """Stream LangGraph tokens directly into StreamingSpeaker (English + Hindi)."""
    current_input = user_input

    while True:
        speaker = StreamingSpeaker()
        printed_header = False

        try:
            async for event in graph.astream_events(
                current_input, config=config, version="v2"
            ):
                if event["event"] == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    token = chunk.content if isinstance(chunk.content, str) else ""
                    if token:
                        if not printed_header:
                            console.print("[bold cyan]JARVIS:[/bold cyan] ", end="")
                            printed_header = True
                        print(token, end="", flush=True)
                        speaker.feed(token)
                elif event["event"] == "on_chat_model_end":
                    output = event["data"].get("output")
                    meta = getattr(output, "response_metadata", {}) or {}
                    if meta.get("done_reason") == "length":
                        eval_cnt = meta.get("eval_count", "?")
                        console.print(
                            f"\n[bold yellow]⚠ Truncated at {eval_cnt} output tokens (done_reason=length).[/bold yellow]"
                        )
                elif event["event"] == "on_tool_start":
                    tool_name = event.get("name", "tool")
                    console.print(f"\n[dim]⚙ Running {tool_name}...[/dim]")
        except GraphRecursionError:
            console.print("\n[bold red]⚠ Hit tool-loop limit (15 steps).[/bold red]")
            speaker.feed("Sir, I hit my tool retry limit and stopped.")
        except Exception as exc:
            console.print(f"\n[bold red]⚠ Graph error:[/bold red] {exc}")
            traceback.print_exc()
            speaker.feed(f"Sir, I ran into an error: {type(exc).__name__}.")
        finally:
            if printed_header:
                print()
            await asyncio.to_thread(speaker.finish)

        state = await graph.aget_state(config)
        if not state.tasks or not state.tasks[0].interrupts:
            if not printed_header:
                msgs = state.values.get("messages", []) if state.values else []
                if (
                    msgs
                    and getattr(msgs[-1], "type", "") == "ai"
                    and isinstance(msgs[-1].content, str)
                    and msgs[-1].content.strip()
                ):
                    fallback_text = msgs[-1].content.strip()
                    console.print(f"[bold cyan]JARVIS:[/bold cyan] {fallback_text}")
                    await speak(fallback_text)
                else:
                    console.print("[bold yellow]⚠ Model returned no visible text tokens.[/bold yellow]")
            break

        payload = state.tasks[0].interrupts[0].value
        tool_list = [tc["name"] for tc in payload.get("tool_calls", [])]
        if desktop_autopilot and tool_list and all(t.startswith("desktop_") for t in tool_list):
            console.print(f"[dim]⚡ Autopilot executing: {', '.join(tool_list)}[/dim]")
            current_input = Command(resume="approve")
            continue

        tool_names = ", ".join(tool_list)
        console.print(f"[bold yellow]⚠ Tier 1 Approval Required:[/bold yellow] {tool_names}")
        await speak(f"Sir, I need your approval to run {tool_names}. Say approve or cancel.")

        decision = await asyncio.to_thread(
            listen_and_transcribe, stop_event, "approve, yes, cancel, reject"
        )
        console.print(f"[dim]Heard decision: {decision}[/dim]")
        approved = any(w in decision.lower() for w in ("approve", "yes", "go ahead", "confirm"))
        current_input = Command(resume="approve" if approved else "reject")


async def main() -> None:
    if not _acquire_single_instance_lock():
        console.print("[bold yellow]⚠ Another JARVIS voice loop is already running.[/bold yellow]")
        return

    console.print("[bold green]Booting JARVIS Voice Loop (0 MB VRAM STT/TTS)...[/bold green]")
    pool, checkpointer = await asyncio.wait_for(get_checkpointer(), timeout=10.0)
    await init_memory_schema(pool)
    memory_store = MemoryStore(pool)

    console.print("[dim][2/4] Connecting MCP servers (8001-8012)...[/dim]")
    try:
        graph, _tools = await asyncio.wait_for(
            build_jarvis_graph(checkpointer, memory_store), timeout=15.0
        )
    except asyncio.TimeoutError:
        console.print("[bold red]⚠ Timed out connecting to an MCP server. Check ~/jarvis_workspace/logs/*.log[/bold red]")
        await pool.close()
        return

    
    # Replace: thread_id = "jarvis-voice"
    thread_id = f"jarvis-voice-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 15,
    }
    stop_event = threading.Event()
    desktop_autopilot = False
    sleep_mode = False
    announced_hard_mute = False

    console.print("[dim][3/4] Checking audio output...[/dim]")
    try:
        await asyncio.wait_for(speak("Voice interface online, sir."), timeout=8.0)
    except asyncio.TimeoutError:
        console.print("[bold yellow]⚠ Audio playback timed out (check Windows default output device).[/bold yellow]")

    console.print("[dim][4/4] Initializing Whisper STT & microphone...[/dim]")

    try:
        while not stop_event.is_set():
            try:
                def _release_single_instance_lock() -> None:
                    global _VOICE_MUTEX_HANDLE
                    if _VOICE_MUTEX_HANDLE and sys.platform == "win32":
                        ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(_VOICE_MUTEX_HANDLE)
                        _VOICE_MUTEX_HANDLE = None
                # 1. Hard mute (Alt+Shift+M) or active visual-stage narration
                if is_hard_muted() or is_stage_speaking():
                    if not announced_hard_mute and is_hard_muted():
                        console.print("[bold yellow]🔇 Muted (press Alt+Shift+M to unmute)...[/bold yellow]")
                        announced_hard_mute = True
                    await asyncio.sleep(0.25)
                    continue
                if announced_hard_mute:
                    console.print("[bold green]🎙 Unmuted — listening again.[/bold green]")
                    announced_hard_mute = False

                stt_prompt = _SLEEP_WHISPER_PROMPT if sleep_mode else _BILINGUAL_WHISPER_PROMPT
                transcript = await asyncio.to_thread(
                    listen_and_transcribe, stop_event, stt_prompt
                )
                prompt = (transcript or "").strip()
                if not prompt:
                    continue

                norm = _normalize_command(prompt)
                
                # 2. Conversation Sleep mode: ignore room chatter until woken up
                if sleep_mode:
                    if any(w in norm for w in _UNMUTE_PHRASES):
                        sleep_mode = False
                        console.print("[bold green]🎙 JARVIS awake.[/bold green]")
                        await speak("I'm listening again, sir.")
                    else:
                        console.print(f"[dim]💤 Ignored while sleeping: {prompt}[/dim]")
                    continue

                # 3. Enter Conversation Sleep mode by voice
                if any(w in norm for w in _MUTE_PHRASES):
                    sleep_mode = True
                    console.print(
                        "[bold yellow]💤 Conversation sleep active. Say 'Jarvis wake up' or 'Unmute' to resume.[/bold yellow]"
                    )
                    await speak("Going quiet, sir. Say Jarvis wake up whenever you need me.")
                    continue

                # 4. Optional strict wake-word filter
                if (REQUIRE_WAKE_WORD or WAKE_WORD_ONLY) and "jarvis" not in norm and "जार्विस" not in prompt:
                    console.print(f"[dim]Ignored (no wake word): {prompt}[/dim]")
                    continue
                if any(w in norm for w in ("jarvis new chat", "reset conversation", "clear context")):
                    await checkpointer.adelete_thread(thread_id)
                    thread_id = f"jarvis-voice-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
                    config["configurable"]["thread_id"] = thread_id
                    console.print("[bold green]🧹 Started a fresh conversation thread.[/bold green]")
                    await speak("Fresh conversation started, sir.")
                    continue

                if any(w in norm for w in ("jarvis exit", "jarvis shutdown", "stop listening")):
                    await speak("Shutting down voice loop, sir.")
                    break

                if any(w in norm for w in ("enable autopilot", "desktop autopilot on", "hands free mode")):
                    desktop_autopilot = True
                    await speak("Desktop autopilot engaged, sir.")
                    continue

                if any(w in norm for w in ("disable autopilot", "desktop autopilot off", "manual approval")):
                    desktop_autopilot = False
                    await speak("Desktop autopilot disengaged, sir.")
                    continue

                console.print(f"[bold white]You:[/bold white] {prompt}")
                await run_voice_turn(
                    graph,
                    {"messages": [HumanMessage(content=prompt)], "mode": "exec"},
                    config,
                    stop_event,
                    desktop_autopilot=desktop_autopilot,
                )

                state = await graph.aget_state(config)
                if state.values and "messages" in state.values:
                    asyncio.create_task(
                        extract_and_store_memories(
                            memory_store, state.values["messages"], thread_id
                        )
                    )
            except KeyboardInterrupt:
                break
            except Exception as exc:
                
                console.print(f"[yellow]⚠ Voice loop error: {exc}[/yellow]")
                await asyncio.sleep(1.5)
    finally:
        stop_event.set()
        await pool.close()
        _release_single_instance_lock()
        console.print("[dim]Voice loop shutdown complete.[/dim]")


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.run(
            main(),
            loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
        )
    else:
        asyncio.run(main())