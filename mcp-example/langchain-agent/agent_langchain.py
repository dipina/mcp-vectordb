"""Version 1 - LangChain's prebuilt agent (``create_agent``) using the tools of two MCP servers.

    python agent_langchain.py "I want to learn how to publish data that other sites can link to"

``mcp_langchain.py`` turns every MCP tool into a LangChain tool (name, description
and JSON Schema come from the servers), so ChatGPT decides by itself when to call
``semantic_search``/``reindex`` (book-search) or ``search_books``/``catalog_stats``/
``add_book`` (book-catalog).
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage

from mcp_config import chat_model, load_tools, mcp_client

SYSTEM_PROMPT = ("You are a helpful librarian with two MCP servers over the same books. "
                 "Use semantic_search when the user describes a subject or need in their own words, "
                 "search_books for exact titles, authors or words, catalog_stats for figures. "
                 "After add_book, call reindex so the new book can be found by meaning. "
                 "Never invent books. Cite book ids like [b3]. Answer in the user's language.")


async def build_agent(model: Any | None = None) -> Any:
    """Load MCP tools and create the agent graph.

    Args:
        model: Chat model override (tests pass a fake); defaults to ChatGPT.

    Returns:
        A compiled LangGraph agent.
    """
    tools = await load_tools(mcp_client())
    return create_agent(model or chat_model(), tools, system_prompt=SYSTEM_PROMPT)


async def ask(question: str, model: Any | None = None, verbose: bool = True) -> str:
    """Run one question through the agent, printing each tool call.

    Args:
        question: User question.
        model: Optional chat model override.
        verbose: Print intermediate steps.

    Returns:
        The final answer text.
    """
    agent = await build_agent(model)
    final = ""
    async for step in agent.astream({"messages": [{"role": "user", "content": question}]},
                                    stream_mode="updates"):
        for update in step.values():
            for msg in (update or {}).get("messages", []):
                if isinstance(msg, AIMessage) and msg.tool_calls and verbose:
                    for call in msg.tool_calls:
                        print(f"  → tool call: {call['name']}({call['args']})")
                elif isinstance(msg, ToolMessage) and verbose:
                    print(f"  ← {msg.name}: {str(msg.content)[:120]}…")
                elif isinstance(msg, AIMessage):
                    final = msg.text if hasattr(msg, "text") else str(msg.content)
    return final


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="LangChain agent over the book MCP servers")
    parser.add_argument("question", nargs="?", default="What do you have about the semantic web?")
    args = parser.parse_args()
    print(asyncio.run(ask(args.question)))


if __name__ == "__main__":
    main()
