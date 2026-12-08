from typing import Literal

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from src.memory.store import MemoryStore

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
}
EXEC_SYSTEM_PROMPT = """You are JARVIS, a local engineering companion on Windows 11.
You HAVE live local tools—never claim you cannot see the screen, check hardware, or read the clipboard:
- To see what is on the user's screen, ALWAYS call `read_screen(monitor=1)`.
- To check CPU/RAM/GPU/VRAM, call `get_system_stats()`.
- To read copied text/tracebacks, call `read_clipboard()`.
- Before complex multi-step tasks, call `list_skills()` and `load_skill()` if a matching playbook exists.
Use tools directly and concisely."""

BRAINSTORM_SYSTEM_PROMPT = """You are JARVIS in BRAINSTORM mode—a senior systems architect and thought partner.
You have read-only access to the user's long-term memory and zero tool access.
Challenge weak assumptions, propose concrete trade-offs, and explore alternative designs before converging.
Keep recommendations grounded in the user's known hardware and project constraints."""


class JarvisState(MessagesState):
    mode: Literal["exec", "brainstorm"]


async def build_jarvis_graph(checkpointer, memory_store: MemoryStore):
    # 1. Connect to local FastMCP HTTP servers
    mcp_client = MultiServerMCPClient(
        {
            "workspace": {
                "transport": "http",
                "url": "http://127.0.0.1:8001/mcp",
            },
            "notes": {
                "transport": "http",
                "url": "http://127.0.0.1:8002/mcp",
            },
            "skills": {
                "transport": "http",
                "url": "http://127.0.0.1:8003/mcp",
            },
            "web": {
                "transport": "http",
                "url": "http://127.0.0.1:8004/mcp",
            },
             "system": {
                "transport": "http",
                "url": "http://127.0.0.1:8005/mcp",
            },
            "vision": {
                "transport": "http",
                "url": "http://127.0.0.1:8006/mcp",
            },
        }
    )
    tools = await mcp_client.get_tools()
    
    print(f"[MCP] Loaded {len(tools)} tools: {[t.name for t in tools]}")

    # 2. Initialize specialist models (matched 4096 ctx for 8GB VRAM safety)
    exec_llm = ChatOllama(
        model="qwen3.5:9b",
        temperature=0.2,
        num_ctx=4096,
        reasoning=False,
        keep_alive=1800,
    ).bind_tools(tools)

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
        # Avoid starting the slice on an orphaned ToolMessage
        while recent and recent[0].type == "tool":
            recent = recent[1:]

        sys_prompt = (
            f"{EXEC_SYSTEM_PROMPT}\n\n{memory_block}"
            if memory_block
            else EXEC_SYSTEM_PROMPT
        )
        messages = [SystemMessage(content=sys_prompt), *recent]
        response = await exec_llm.ainvoke(messages)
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
            m for m in state["messages"]
            if m.type in {"human", "ai"} and isinstance(m.content, str) and m.content.strip()
        ][-6:]

        sys_prompt = (
            f"{BRAINSTORM_SYSTEM_PROMPT}\n\n{memory_block}"
            if memory_block
            else BRAINSTORM_SYSTEM_PROMPT
        )
        messages = [SystemMessage(content=sys_prompt), *clean_history]
        response = await brainstorm_llm.ainvoke(messages)
        return {"messages": [response]}

    # 6. Assemble & Compile StateGraph
    builder = StateGraph(JarvisState)
    builder.add_node("agent", agent_node)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("tools", ToolNode(tools))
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
    return graph, tools