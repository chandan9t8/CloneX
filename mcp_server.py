"""CloneX MCP server: exposes the notes vault to MCP clients over stdio.

Run:  python mcp_server.py
Tools: search_notes, ask_notes, sync_vault

Over stdio, stdout carries the MCP protocol, so nothing else may print to it.
Each tool runs with stdout redirected to stderr.
"""

import contextlib
import os
import sys
from functools import wraps
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

import sync
from brain.query import ask
from store.vector_store import VectorStore

ROOT = Path(__file__).resolve().parent
DB_PATH = str(ROOT / "brain_db")  # absolute: clients start the server from any folder

load_dotenv(ROOT / ".env")

mcp = FastMCP("clonex")


def _quiet(fn):
    """Send anything a tool prints to stderr so it can't corrupt the protocol."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        with contextlib.redirect_stdout(sys.stderr):
            return fn(*args, **kwargs)
    return wrapper


@mcp.tool()
@_quiet
def search_notes(query: str, top_k: int = 5) -> list[dict]:
    """Semantic search over the user's Obsidian notes.

    Returns the closest note chunks, best first, each with title, folder,
    heading, similarity score (0-1, higher is closer) and the chunk text.
    Use this to answer from the notes yourself.
    """
    top_k = max(1, min(top_k, 20))
    hits = VectorStore(db_path=DB_PATH).search(query, top_k=top_k)
    return [
        {
            "title": h["title"],
            "folder": h["folder"],
            "heading": h["heading"],
            "score": round(h["score"], 3),
            "text": h["text"],
        }
        for h in hits
    ]


@mcp.tool()
@_quiet
def ask_notes(question: str) -> dict:
    """Answer a question from the user's notes with CloneX's own RAG pipeline.

    The answer is written by the chat model set in config.yaml (a local
    Ollama model by default). Returns {"answer", "sources"}; sources is empty
    when no note was relevant enough.
    """
    return ask(question, db_path=DB_PATH)


@mcp.tool()
@_quiet
def sync_vault() -> dict:
    """Re-ingest the Obsidian vault so new and edited notes become searchable.

    Safe to run repeatedly. Re-embeds every chunk with OpenAI, so it takes a
    while and costs a little. Returns counts of notes, chunks and upserted chunks.
    """
    vault_path = os.environ.get("VAULT_PATH", "").strip()
    if not vault_path:
        raise ValueError("VAULT_PATH is not set in .env")
    return sync.run(vault_path, db_path=DB_PATH)


if __name__ == "__main__":
    mcp.run()  # stdio transport
