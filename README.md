# CloneX

A RAG-based personal knowledge assistant that lets you chat with your Obsidian notes. Ingests your vault, stores embeddings locally in ChromaDB, and answers questions with a local model via [Ollama](https://ollama.com) by default (OpenAI and HuggingFace are also supported).

## How it works

```
Obsidian vault (.md files)
        │
        ▼
sync.py  →  load → chunk → embed → store in ChromaDB (brain_db/)
        │
        ▼
cli.py ask "..."  →  retrieve top-k chunks → chat model synthesizes answer
                                               (Ollama by default)

Each question is traced in Langfuse (optional).
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install [Ollama](https://ollama.com) and pull a chat model:

```bash
brew install ollama   # or download the app from ollama.com
ollama serve          # the desktop app starts this for you
ollama pull qwen2.5:7b
```

`qwen2.5:7b` (~4.7 GB) runs comfortably on a 16 GB Apple Silicon Mac. For better answers, pull `qwen2.5:14b` (~9 GB) and set it as `llm.ollama.model` in `config.yaml`.

Create a `.env` file:

```
OPENAI_API_KEY=sk-...                       # used for embeddings
VAULT_PATH=/path/to/your/obsidian/vault

# Optional: Langfuse tracing
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

### Tracing with Langfuse (optional)

Each question is traced in [Langfuse](https://langfuse.com): the question, the answer and the sources retrieved. Create a project in Langfuse, copy its keys into `.env` as above, and the CLI prints `Langfuse client is authenticated and ready!` on startup.

Without the keys, Langfuse prints an authentication warning and turns itself off; everything else still works.

### Choosing a chat backend

Model settings live in [`config.yaml`](config.yaml); API keys stay in `.env`. Set `llm.backend` to switch where answers come from:

```yaml
llm:
  backend: ollama        # ollama | openai | hf
  ollama:
    base_url: http://localhost:11434/v1
    model: qwen2.5:7b
```

| `llm.backend` | Default model | Needs |
|---|---|---|
| `ollama` | `qwen2.5:7b` | Ollama running locally |
| `openai` | `gpt-4o-mini` | `OPENAI_API_KEY` in `.env` |
| `hf` | `Qwen/Qwen2.5-72B-Instruct` | `HF_TOKEN` in `.env` and paid [Inference Providers](https://huggingface.co/settings/billing) credits |

Each backend has its own section (`llm.ollama`, `llm.openai`, `llm.hf`) with its `model` and, where needed, `base_url`.

## Usage

**Ingest your vault** (run once, re-run anytime — it's idempotent):

```bash
python sync.py
```

**Ask a question:**

```bash
python cli.py ask "What do I know about binary trees?"
```

Output:

```
A binary tree has at most 2 children per node, exactly 1 root...

Sources:
  [0.921] DSA/7. Trees › Trees
  [0.874] DSA/7. Trees › Array representation
```

## MCP server

`mcp_server.py` exposes your notes to MCP clients such as Claude Code or Claude Desktop, over stdio.

| Tool | What it does |
|---|---|
| `search_notes(query, top_k=5)` | Returns the closest note chunks (title, folder, heading, score, text) so the client's own model can answer from them. `top_k` is capped at 20 |
| `ask_notes(question)` | Runs CloneX's RAG pipeline and returns `{"answer", "sources"}`, written by the chat model in `config.yaml` |
| `sync_vault()` | Re-ingests the vault, like `python sync.py`, and returns the counts. Re-embeds everything, so it takes a while |

Register it with Claude Code, using absolute paths:

```bash
claude mcp add clonex -- /path/to/CloneX/.venv/bin/python /path/to/CloneX/mcp_server.py
```

For Claude Desktop, add it to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "clonex": {
      "command": "/path/to/CloneX/.venv/bin/python",
      "args": ["/path/to/CloneX/mcp_server.py"]
    }
  }
}
```

The server loads `.env` and `brain_db/` from the repo folder, so it works whichever folder the client starts it from. `search_notes` still needs `OPENAI_API_KEY` to embed the query; `ask_notes` also needs the chat backend running (Ollama by default).

## Chat host

`host.py` is a small MCP host of its own: a terminal chat that starts the MCP server, gives its tools to the chat model in `config.yaml`, and runs whatever tools the model asks for. You don't need Claude Desktop to use it.

```bash
python host.py                                   # chat at a > prompt
python host.py "What do I know about hashing?"   # answer one question and exit
```

At the prompt, type `reset` to clear the conversation and `quit` (or Ctrl+D) to exit. Follow-up questions remember the earlier ones.

```
> what do I know about self attention from my notes?
  → search_notes({'query': 'self attention', 'top_k': 5})
    ✓ 4202 characters back

- Self attention is a mechanism where each token ... [2 Self Attention Mechanism]
- ... Query and Key are multiplied (dot product) ... [Attention is all you need]
```

- **Tool lines**: each `→` line is a tool call the model made, and `✓`/`✗` is how it went.
- **Citations**: points from your notes end with the note's title in brackets; anything the model adds itself is marked `[general knowledge]`.
- **When it searches**: the model searches only when the question is about your notes. A general question like "how do I reverse a list?" is answered directly; add "from my notes" to make it search.
- **Model size**: with `qwen2.5:7b` tool calls and citations mostly work but occasionally slip. A larger `llm.ollama.model`, or `llm.backend: openai`, is more reliable.

## Project structure

```
ingest/
  obsidian.py     # loads .md files, strips wikilinks and frontmatter
  chunker.py      # splits documents into embedding-sized chunks
store/
  vector_store.py # ChromaDB wrapper — upsert and search
brain/
  llm.py          # picks the chat backend (Ollama / OpenAI / HuggingFace)
  query.py        # retrieves chunks, calls the chat model for a synthesized answer
sync.py           # ingestion entry point
cli.py            # query entry point
mcp_server.py     # MCP server: search_notes, ask_notes, sync_vault
host.py           # terminal chat host that uses the MCP server's tools
config.yaml       # chat backend and model settings
```

## Running tests

```bash
python -m pytest
```
