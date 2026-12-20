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
                          │                    (Ollama by default)
                          └─ no vault results? → DuckDuckGo web search (via smolagents)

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

Each question is traced in [Langfuse](https://langfuse.com): the question, the answer and the sources retrieved, plus the web search when the fallback runs. Create a project in Langfuse, copy its keys into `.env` as above, and the CLI prints `Langfuse client is authenticated and ready!` on startup.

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
agents/
  agent.py        # smolagents ToolCallingAgent with DuckDuckGo web search fallback
sync.py           # ingestion entry point
cli.py            # query entry point
config.yaml       # chat backend and model settings
```

## Running tests

```bash
python -m pytest
```
