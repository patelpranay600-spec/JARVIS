import os
from typing import Literal

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from datetime import datetime
from src.core.router import route_tool_groups
from src.memory.store import MemoryStore
import re
from langchain_core.messages import SystemMessage

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_ASK_ENGLISH_RE = re.compile(
    r"\b(in english|english please|english only|reply in english|speak english)\b|अंग्रे[ज़ज]ी में",
    re.IGNORECASE,
)
_ASK_HINDI_RE = re.compile(
    r"\b(in hindi|hindi please|hindi me|hindi mein|reply in hindi|speak hindi)\b|हिं?दी में",
    re.IGNORECASE,
)
TODAY_STR = datetime.now().strftime("%B %d, %Y")
TIER_1_TOOLS = {
    "write_file",
    "run_powershell",
    "run_pytest",
    "save_note",
    "add_task",
    "complete_task",
    "save_skill",
    "write_clipboard",
    "open_app_or_url",
    "kill_process",
    "notion_append_note",
    "notion_create_page",
    "run_python",
    "browser_click",
    "browser_fill",
    "desktop_open_app",
    "desktop_mouse",
    "desktop_click_label",
    "desktop_type",
    "desktop_hotkey",
    "animate_manim",
    
}

EXEC_SYSTEM_PROMPT = """You are JARVIS, a local engineering companion on Windows 11.
You HAVE live local tools—never claim you cannot see the screen, check hardware, or read the clipboard:
- To see what is on the user's screen, ALWAYS call `read_screen(monitor=1)`.
- To check CPU/RAM/GPU/VRAM, call `get_system_stats()`.
- To read copied text/tracebacks, call `read_clipboard()`.
- Current date: {TODAY_STR}. Always use the current year and latest search results rather than outdated training dates.
- When answering in Hindi (Devanagari), keep responses concise (3 to 5 brief bullet points, under 120 words total) so spoken voice synthesis stays fast and never truncates.
- NEVER say "I'll do X" or "Let me run Y" without actually emitting the tool call in the exact same turn.
- If a user asks to create a file or run code, call the tool immediately—do not narrate your plan first.
Default to English unless the user speaks in Hindi or explicitly asks for Hindi.
- When search_web runs for live prices, news, or dates, include today's date ({TODAY_STR}) in the query and cite only numbers explicitly present in the tool output. Never fall back to memorized historical prices.
- Before complex multi-step tasks, call `list_skills()` and `load_skill()` if a matching playbook exists.
- For desktop UI interaction: call desktop_screen_state first to see open windows and exact element coordinates.
- When calling desktop_hotkey or desktop_type for a specific app (like Chrome or Notepad), always pass window_title (e.g. window_title="Chrome") so it targets the right window.
- NEVER claim a webpage loaded or an action succeeded unless the tool output's "Window after:" or desktop_screen_state confirms the expected window/page title. If a tool returns FAILED or WARNING, report the exact failure honestly.
- Prefer desktop_click_label over raw desktop_mouse coordinates whenever clicking a named button, tab, or field.
- When the user asks to animate, visualize, or visually teach a concept or paper doubt, call animate_concept_scene with 3 to 5 clear steps (nodes placed at x: 10-90, y: 15-85, edges with packet: true for data flow, and latex for formulas).
- If the user says "explain this on my screen" or points to a research paper open on screen, call vision first to read the screen, then call animate_concept_scene to build an interactive animation for that exact concept.
- Use animate_custom_visual for animated math plots or physics canvases, and animate_manim only when the user explicitly requests a Manim MP4 video.
"  - In animate_concept_scene, pass pure KaTeX in the `latex` field WITHOUT `$` or `$$` delimiters (e.g. `\\text{score}_{ij} = q_i \\cdot k_j`)."
- For animate_concept_scene, include a `narration` field on every step written in clear spoken English (pronounce formulas in words, e.g. "Q times K transpose divided by the square root of d k"), and pure KaTeX in `latex` without `$` delimiters.
- Once animate_concept_scene returns SUCCESS, reply with only one brief confirmation sentence because the animation window narrates every step aloud automatically.
- When the user asks to snip or box an equation, diagram, or passage on screen and explain it visually: first call vision_snip_region, wait for the extracted PASSAGE_TEXT and EQUATIONS_LATEX, and then immediately call animate_concept_scene to build a 3-5 step voice-synced visual walkthrough of that exact boxed content.
- LANGUAGE MATCHING: Automatically reply in the same language the user uses.
- If the user speaks or writes in Hindi or Hinglish (or asks for a Hindi explanation), reply in natural conversational Hindi written in Devanagari script (हिन्दी). Keep standard technical terms, code identifiers, and tool names in English (e.g., "Python", "Attention", "Chrome", "API").
- If the user speaks or writes in English, reply in English.
- When calling animate_concept_scene after a Hindi request, write each step's `caption` and `narration` in natural Devanagari Hindi (keeping pure KaTeX in `latex`) so the animation narrates in Hindi.
- When the user asks to animate or visually explain a concept, call animate_concept_scene directly with title, subtitle, and steps (a JSON array of 3-5 step objects with heading, caption, latex, nodes at x: 10-90 / y: 15-85, edges, and highlights).
Use tools directly and concisely."""

BRAINSTORM_SYSTEM_PROMPT = """You are JARVIS in BRAINSTORM mode—a senior systems architect and thought partner.
You have read-only access to the user's long-term memory and zero tool access.
Challenge weak assumptions, propose concrete trade-offs, and explore alternative designs before converging.
Keep recommendations grounded in the user's known hardware and project constraints."""


class JarvisState(MessagesState):
    mode: Literal["exec", "brainstorm"]

def _detect_target_language(user_text: str) -> str:
    if _ASK_ENGLISH_RE.search(user_text):
        return "English"
    if _ASK_HINDI_RE.search(user_text) or _DEVANAGARI_RE.search(user_text):
        return "Hindi"
    return "English"

def _build_server_configs() -> dict[str, dict]:
    context7_key = os.getenv("CONTEXT7_API_KEY", "").strip()
    context7_cfg: dict = {
        "transport": "http",
        "url": "https://mcp.context7.com/mcp",
    }
    if context7_key:
        context7_cfg["headers"] = {"Authorization": f"Bearer {context7_key}"}

    return {
        "workspace": {"transport": "http", "url": "http://127.0.0.1:8001/mcp"},
        "notes": {"transport": "http", "url": "http://127.0.0.1:8002/mcp"},
        "skills": {"transport": "http", "url": "http://127.0.0.1:8003/mcp"},
        "web": {"transport": "http", "url": "http://127.0.0.1:8004/mcp"},
        "system": {"transport": "http", "url": "http://127.0.0.1:8005/mcp"},
        "vision": {"transport": "http", "url": "http://127.0.0.1:8006/mcp"},
        "notion": {"transport": "http", "url": "http://127.0.0.1:8007/mcp"},
        "github": {"transport": "http", "url": "http://127.0.0.1:8008/mcp"},
        "context7": context7_cfg,
        "sandbox": {"transport": "http", "url": "http://127.0.0.1:8009/mcp"},
        "browser": {"transport": "http", "url": "http://127.0.0.1:8010/mcp"},
        "desktop": {"transport": "http", "url": "http://127.0.0.1:8011/mcp"},
        "animator": {"transport": "http", "url": "http://127.0.0.1:8012/mcp"},
    }


async def build_jarvis_graph(checkpointer, memory_store: MemoryStore):
    # 1. Connect to local FastMCP HTTP servers & remote Context7
    server_configs = _build_server_configs()
    mcp_client = MultiServerMCPClient(server_configs)

    # Load tools grouped by server so the router can bind subsets per turn
    tools_by_server: dict[str, list] = {}
    all_tools: list = []
    for server_name in server_configs:
        try:
            srv_tools = await mcp_client.get_tools(server_name=server_name)
            tools_by_server[server_name] = srv_tools
            all_tools.extend(srv_tools)
        except Exception as exc:
            tools_by_server[server_name] = []
            detail = exc.exceptions[0] if hasattr(exc, "exceptions") else exc
            print(f"[MCP] Skipping '{server_name}' (unavailable): {detail!r}")


    # 2. Initialize local Ollama models
    base_exec_llm = ChatOllama(
        model="qwen3.5:9b",
        temperature=0.2,
        num_ctx=8192,
        reasoning=False,
        keep_alive=1800,
    )

    brainstorm_llm = ChatOllama(
        model="deepseek-r1:8b",  # Or "qwen3.5:9b" with reasoning=True for zero VRAM swap
        temperature=0.6,
        num_ctx=8192,
        num_predict=2048,        # Hard cap so it can never run for 5 minutes
        repeat_penalty=1.15,     # Breaks verbatim repetition spirals
        keep_alive=1800,
    )

    # 3. Supervisor Router (deterministic, zero extra LLM call)
    def route_from_supervisor(state: JarvisState) -> Literal["agent", "brainstorm"]:
        return "brainstorm" if state.get("mode") == "brainstorm" else "agent"

    # 4. Execution Branch (Read/Write + Tools)
    async def agent_node(state: JarvisState):
        last_msg = state["messages"][-1]
        memory_block = ""
        if last_msg.type == "human" and isinstance(last_msg.content, str):
            memory_block = await memory_store.retrieve_context(last_msg.content)

        # Keep recent window so old thread history doesn't blow num_ctx=4096
        recent = state["messages"][-10:]
        while recent and recent[0].type == "tool":
            recent = recent[1:]

        # Dynamically bind only the relevant MCP tool groups for this turn
        active_groups, active_tools = route_tool_groups(recent, tools_by_server)
        routed_llm = (
            base_exec_llm.bind_tools(active_tools) if active_tools else base_exec_llm
        )

        sys_prompt = (
            f"{EXEC_SYSTEM_PROMPT}\n\n"
            f"[Active tool groups: {', '.join(active_groups)}]\n\n"
            f"{memory_block}"
            if memory_block
            else f"{EXEC_SYSTEM_PROMPT}\n\n[Active tool groups: {', '.join(active_groups)}]"
        )
        messages = [SystemMessage(content=sys_prompt), *recent]
        response = await routed_llm.ainvoke(messages)
        target_lang = _detect_target_language(str(last_msg.content))

        if target_lang == "English":
            lang_guard = SystemMessage(
                content=(
                    "OUTPUT LANGUAGE LOCK: Reply strictly in English using Latin script only. "
                    "Do not output any Hindi or Devanagari characters, even if earlier messages "
                    "or web search results contain Hindi."
                )
            )
        else:
            lang_guard = SystemMessage(
                content=(
                    "OUTPUT LANGUAGE LOCK: Reply strictly in natural Hindi using Devanagari script "
                    "(concise, under 120 words for voice)."
                )
            )

        # Keep EXEC_SYSTEM_PROMPT first, history in the middle, and lang_guard last for recency
        call_messages = [SystemMessage(content=EXEC_SYSTEM_PROMPT), *state["messages"], lang_guard]
        response = await routed_llm.ainvoke(call_messages)
        return {"messages": [response]}

    def route_after_agent(
        state: JarvisState,
    ) -> Literal["approval_gate", "tools", "__end__"]:
        last_msg = state["messages"][-1]
        if not getattr(last_msg, "tool_calls", None):
            return END

        for tc in last_msg.tool_calls:
            if tc["name"] in TIER_1_TOOLS:
                return "approval_gate"
        return "tools"

    async def approval_gate(state: JarvisState) -> Command[Literal["tools", "agent"]]:
        last_msg = state["messages"][-1]
        pending_calls = [
            {"name": tc["name"], "args": tc["args"], "id": tc["id"]}
            for tc in last_msg.tool_calls
        ]

        decision = interrupt(
            {
                "action": "tier_1_approval",
                "tool_calls": pending_calls,
            }
        )

        if decision == "approve":
            return Command(goto="tools")

        rejections = [
            ToolMessage(
                tool_call_id=tc["id"],
                name=tc["name"],
                content="REJECTED BY USER: Do not execute this action.",
            )
            for tc in last_msg.tool_calls
        ]
        return Command(goto="agent", update={"messages": rejections})

    # 5. Brainstorm Branch (Read-Only Memory, No Tools)
    async def brainstorm_node(state: JarvisState):
        last_msg = state["messages"][-1]
        memory_block = ""
        if last_msg.type == "human" and isinstance(last_msg.content, str):
            memory_block = await memory_store.retrieve_context(
                last_msg.content, semantic_k=5, episodic_k=3
            )

        # Keep only plain human/AI text messages so tool history never corrupts the template
        clean_history = [
            m
            for m in state["messages"]
            if m.type in {"human", "ai"}
            and isinstance(m.content, str)
            and m.content.strip()
        ][-6:]

        sys_prompt = (
            f"{BRAINSTORM_SYSTEM_PROMPT}\n\n{memory_block}"
            if memory_block
            else BRAINSTORM_SYSTEM_PROMPT
        )
        messages = [SystemMessage(content=sys_prompt), *clean_history]
        response = await brainstorm_llm.ainvoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(all_tools)

    # 6. Assemble & Compile StateGraph
    builder = StateGraph(JarvisState)
    builder.add_node("agent", agent_node)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("tools", tool_node)
    builder.add_node("brainstorm", brainstorm_node)

    builder.add_conditional_edges(
        START,
        route_from_supervisor,
        {"agent": "agent", "brainstorm": "brainstorm"},
    )
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"approval_gate": "approval_gate", "tools": "tools", END: END},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("brainstorm", END)

    graph = builder.compile(checkpointer=checkpointer)
    return graph, all_tools
