"""Version 2 - an explicit LangGraph graph: memory, MCP prompt/resources and human approval.

    python agent_langgraph.py                          # interactive chat
    python agent_langgraph.py --prompt "linked data"   # start from the server's MCP prompt

Graph::

    START → agent ──(tool calls?)──► approve ──► tools ──► agent …
               └──(no)──► END        (pauses only before write tools)

* Tools come from two MCP servers (book-catalog and book-search). Their MCP
  annotations decide which ones need a human "yes" (LangGraph ``interrupt``):
  read-only or idempotent tools (``search_books``, ``semantic_search``, ``reindex``)
  run directly; ``add_book`` waits for approval.
* ``InMemorySaver`` checkpoints the conversation per ``thread_id`` (multi-turn).
* The MCP *resource* ``catalog://books`` is injected as context and the MCP
  *prompt* ``recommend_reading`` can seed the conversation.
"""

from __future__ import annotations

import argparse
import asyncio
import uuid
from typing import Any, Literal

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from mcp_config import CATALOG, chat_model, load_tools, mcp_client


def needs_approval(tool: Any) -> bool:
    """Decide from the MCP annotations (copied into ``tool.metadata`` by mcp_langchain.py).

    Args:
        tool: A LangChain tool built from an MCP tool.

    Returns:
        True for tools that change state in a non-repeatable way (here: ``add_book``).
    """
    meta = tool.metadata or {}
    return not (meta.get("readOnlyHint") or meta.get("idempotentHint"))


async def build_graph(model: Any | None = None, include_catalog: bool = True) -> Any:
    """Assemble and compile the graph.

    Args:
        model: Chat model override (tests pass a fake); defaults to ChatGPT.
        include_catalog: Inject the ``catalog://books`` resource into the system prompt.

    Returns:
        A compiled graph with an in-memory checkpointer.
    """
    client = mcp_client()
    tools = await load_tools(client)
    writes = {t.name for t in tools if needs_approval(t)}
    system = ("You are a helpful librarian with two MCP servers over the same books. Use semantic_search "
              "for subjects described in the user's own words, search_books for exact words, titles or "
              "authors. After add_book, call reindex. Never invent books; cite ids like [b3]. "
              "Ask before adding books unless the user clearly asked to add one.")
    if include_catalog:
        catalog = await client.read_resource(CATALOG, "catalog://books")
        system += "\n\nCurrent catalog (MCP resource catalog://books):\n" + catalog
    llm = (model or chat_model()).bind_tools(tools)

    async def agent(state: MessagesState) -> dict[str, list[Any]]:
        """Let the model answer or request tool calls."""
        return {"messages": [await llm.ainvoke([SystemMessage(system), *state["messages"]])]}

    def route(state: MessagesState) -> Literal["approve", "__end__"]:
        """Go to the approval step when the last message contains tool calls."""
        last = state["messages"][-1]
        return "approve" if isinstance(last, AIMessage) and last.tool_calls else END

    def approve(state: MessagesState) -> Command[Literal["tools", "agent"]]:
        """Human-in-the-loop: pause before write tools; read-only tools pass straight through."""
        calls = state["messages"][-1].tool_calls
        risky = [c for c in calls if c["name"] in writes]
        if not risky:
            return Command(goto="tools")
        answer = interrupt({"question": "Allow these write operations?",
                            "calls": [{"name": c["name"], "args": c["args"]} for c in risky]})
        if str(answer).strip().lower() in {"y", "yes", "s", "si", "sí"}:
            return Command(goto="tools")
        refusals = [ToolMessage(content="The user rejected this action.", tool_call_id=c["id"], name=c["name"])
                    for c in calls]
        return Command(goto="agent", update={"messages": refusals})

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("approve", approve)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route)
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=InMemorySaver())


async def turn(graph: Any, thread: dict[str, Any], user_input: Any, ask_human: Any = input) -> str:
    """Run one user turn, handling approval interrupts until the graph finishes.

    Args:
        graph: Compiled graph.
        thread: Config with ``configurable.thread_id``.
        user_input: Initial input (dict with messages) for this turn.
        ask_human: Callable used to ask for approval (``input`` by default).

    Returns:
        The assistant's final text for this turn.
    """
    payload = user_input
    while True:
        result = await graph.ainvoke(payload, thread)
        pending = result.get("__interrupt__")
        if not pending:
            return result["messages"][-1].content
        info = pending[0].value
        print(f"\n⚠️  {info['question']}")
        for call in info["calls"]:
            print(f"   {call['name']}({call['args']})")
        payload = Command(resume=ask_human("   Approve? [y/N] "))


async def chat(prompt_topic: str | None) -> None:
    """Interactive loop (Ctrl+D or 'exit' to quit).

    Args:
        prompt_topic: If given, start from the server's ``recommend_reading`` MCP prompt.
    """
    graph = await build_graph()
    thread = {"configurable": {"thread_id": str(uuid.uuid4())}}
    if prompt_topic:
        messages = await mcp_client().get_prompt(CATALOG, "recommend_reading",
                                                 {"topic": prompt_topic, "level": "beginner"})
        print(f"[MCP prompt] {messages[0].content}\n")
        print(await turn(graph, thread, {"messages": messages}))
    while True:
        try:
            question = input("\nyou> ").strip()
        except EOFError:
            break
        if question.lower() in {"exit", "quit", ""}:
            break
        print(await turn(graph, thread, {"messages": [{"role": "user", "content": question}]}))


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="LangGraph agent over the book MCP servers")
    parser.add_argument("--prompt", metavar="TOPIC", help="seed the chat with the MCP prompt recommend_reading")
    args = parser.parse_args()
    asyncio.run(chat(args.prompt))


if __name__ == "__main__":
    main()
