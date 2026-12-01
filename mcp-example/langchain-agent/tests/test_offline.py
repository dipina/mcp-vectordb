"""Offline end-to-end tests: real MCP server + real LangChain/LangGraph code, scripted LLM.

No OpenAI key needed: ``ScriptedChatModel`` replays pre-written AI messages
(including tool calls). The Book Catalog server is launched over stdio with this
same Python; the optional book-search server is disabled (it needs PostgreSQL).
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))


class ScriptedChatModel(BaseChatModel):
    """A fake chat model that returns the next scripted AIMessage on every call."""

    script: list[AIMessage]
    seen: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        self.seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


@pytest.fixture(autouse=True)
def stdio_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real server over stdio against a temporary copy of the catalog."""
    data = tmp_path / "books.json"
    shutil.copy(HERE.parent / "books.json", data)
    monkeypatch.setenv("MCP_TRANSPORT", "stdio")
    monkeypatch.setenv("SEARCH_MCP_URL", "")
    monkeypatch.setenv("BOOKS_FILE", str(data))


def call(name: str, args: dict[str, Any], cid: str) -> AIMessage:
    """Build an AI message that requests one tool call."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": cid, "type": "tool_call"}])


@pytest.mark.anyio
async def test_langchain_agent_calls_mcp_tool() -> None:
    from agent_langchain import ask

    model = ScriptedChatModel(script=[call("search_books", {"query": "sparql"}, "c1"),
                                      AIMessage(content="You have Learning SPARQL [b3].")])
    answer = await ask("Books on SPARQL?", model=model, verbose=False)
    assert "[b3]" in answer
    tool_result = model.seen[-1][-1]
    assert tool_result.type == "tool" and "Learning SPARQL" in str(tool_result.content)


@pytest.mark.anyio
async def test_langgraph_requires_approval_for_write_tools() -> None:
    from agent_langgraph import build_graph, turn

    new_book = {"title": "Web Accessibility Cookbook", "author": "Manuel Matuzović", "year": 2024,
                "topics": ["accessibility"]}
    model = ScriptedChatModel(script=[
        call("catalog_stats", {}, "r1"),                    # read-only: no approval needed
        call("add_book", new_book, "w1"),                   # write: interrupt
        AIMessage(content="OK, I did not add it."),
        call("add_book", new_book, "w2"),
        AIMessage(content="Added [b18]."),
    ])
    graph = await build_graph(model=model)
    thread = {"configurable": {"thread_id": "t1"}}
    asked: list[str] = []

    def human(answer: str):
        def _ask(prompt: str) -> str:
            asked.append(prompt)
            return answer
        return _ask

    msg = {"messages": [{"role": "user", "content": "Add Web Accessibility Cookbook"}]}
    assert await turn(graph, thread, msg, ask_human=human("n")) == "OK, I did not add it."
    assert len(asked) == 1                                   # only add_book triggered approval
    assert "Current catalog" in model.seen[0][0].content     # MCP resource injected as context
    assert await turn(graph, thread, msg, ask_human=human("y")) == "Added [b18]."
    assert "Web Accessibility Cookbook" in Path(os.environ["BOOKS_FILE"]).read_text()




@pytest.mark.anyio
async def test_bridge_converts_schemas_annotations_and_prompts() -> None:
    from mcp_config import CATALOG, mcp_client

    client = mcp_client()
    tools = {t.name: t for t in await client.get_tools()}
    assert set(tools) == {"search_books", "add_book", "catalog_stats"}          # book-search disabled
    assert tools["search_books"].args["query"]["type"] == "string"           # JSON Schema from MCP
    assert tools["search_books"].metadata["readOnlyHint"] is True
    assert tools["add_book"].metadata["readOnlyHint"] is False
    messages = await client.get_prompt(CATALOG, "recommend_reading", {"topic": "rdf"})
    assert messages[0].type == "human" and "rdf" in messages[0].content


@pytest.mark.anyio
async def test_agent_uses_both_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    """book-catalog + book-search over stdio; needs the pgvector database (skipped otherwise)."""
    try:
        import psycopg

        url = os.environ.get("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")
        with psycopg.connect(url, connect_timeout=2) as conn:
            conn.execute("SELECT 1 FROM books LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"pgvector database not available: {exc}")
    monkeypatch.setenv("SEARCH_MCP_URL", "stdio")       # any non-empty value enables it
    monkeypatch.setenv("EMBEDDER", "hashing")
    monkeypatch.setenv("DATABASE_URL", url)
    from agent_langchain import ask

    model = ScriptedChatModel(script=[
        call("reindex", {}, "c1"),
        call("semantic_search", {"query": "SPARQL query language for RDF graphs", "k": 1}, "c2"),
        AIMessage(content="Learning SPARQL [b3]."),
    ])
    assert await ask("Something on querying RDF?", model=model, verbose=False) == "Learning SPARQL [b3]."
    search_result = str(model.seen[-1][-1].content)
    assert '"uri": "books://b3"' in search_result                 # result links back to the catalog


@pytest.fixture()
def anyio_backend() -> str:
    return "asyncio"
