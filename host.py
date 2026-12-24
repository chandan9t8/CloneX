"""A minimal MCP host for CloneX.

Run:  python host.py                  chat at a > prompt (quit to exit, reset to start over)
      python host.py "your question"  answer one question and exit

Part 1: start mcp_server.py as a child process and connect to it over stdio.
Part 2: ask the server which tools it offers.
Part 3: describe those tools to the chat model.
Part 4: run the tools the model asks for and feed the results back until it answers.
Part 5: a chat prompt that keeps the conversation between questions.
"""

import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Tool
from openai import OpenAI

from brain.llm import get_llm_config

ROOT = Path(__file__).resolve().parent
MAX_TOOL_ROUNDS = 5  # stops a confused model from calling tools forever
load_dotenv(ROOT / ".env")  # API keys, in case config.yaml picks openai or hf

SYSTEM_PROMPT = """\
You are a personal knowledge assistant with access to the user's Obsidian notes.
To answer questions about what the user knows or has written, call search_notes
and answer from the results. Answer general questions directly.

When you use search_notes results, answer as a bulleted list and end every
bullet with the title of the note it came from, in square brackets. Do not
collect citations at the end. Mark anything you add from your own knowledge
(examples, code, extra explanation) with [general knowledge]. Ignore results
that are not relevant to the question and never cite them. If no result is
relevant, say the notes don't cover it.

Example format (made-up titles; use the real ones from the results):
- A hash map gives average O(1) lookups. [Hashing Basics]
- Collisions are handled by chaining or open addressing. [Week 3 Lecture]
- Python's dict is a hash map with open addressing. [general knowledge]\
"""

# How to start the server: the same Python that runs this host (the venv's),
# with an absolute path so the host works from any folder.
SERVER = StdioServerParameters(
    command=sys.executable,
    args=[str(ROOT / "mcp_server.py")],
)


def print_tool(tool: Tool) -> None:
    """Print a tool's name, its parameters and the first line of its description."""
    props = tool.inputSchema.get("properties", {})
    required = set(tool.inputSchema.get("required", []))
    params = ", ".join(
        f"{name}: {spec.get('type', 'any')}"
        + ("" if name in required else f" = {spec.get('default')!r}")
        for name, spec in props.items()
    )
    summary = (tool.description or "").strip().split("\n")[0]
    print(f"  {tool.name}({params})")
    print(f"      {summary}")


def to_openai_tool(tool: Tool) -> dict:
    """Convert an MCP tool to the OpenAI function-calling format.

    MCP's inputSchema is already JSON Schema, which is what OpenAI-style
    APIs (including Ollama's) expect for "parameters", so it copies across.
    """
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.inputSchema,
        },
    }


async def call_tool(session: ClientSession, name: str, raw_args: str) -> str:
    """Run one tool call through MCP and return its result as text for the model.

    Problems (bad JSON from the model, a tool raising) come back as text too,
    so the model can see what went wrong and try again instead of crashing the host.
    """
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError as e:
        return f"Error: arguments were not valid JSON ({e}). Call {name} again with valid JSON."

    print(f"  → {name}({args})")
    result = await session.call_tool(name, args)

    # A tool result is a list of content blocks; ours are all text.
    text = "\n".join(block.text for block in result.content if block.type == "text")
    if result.isError:
        print(f"    ✗ {text[:200]}")
        return f"Error from {name}: {text}"
    print(f"    ✓ {len(text)} characters back")
    return text


async def run_turn(
    session: ClientSession,
    llm: OpenAI,
    model: str,
    messages: list,
    tools: list[dict],
) -> str:
    """Let the model call tools until it writes a plain answer; return that answer.

    `messages` is extended in place with every model reply and tool result,
    so the conversation keeps its full history.
    """
    for _ in range(MAX_TOOL_ROUNDS):
        reply = llm.chat.completions.create(model=model, messages=messages, tools=tools)
        msg = reply.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        if not msg.tool_calls:
            return msg.content or ""

        # Run every requested call and hand each result back, matched by its id.
        for call in msg.tool_calls:
            result = await call_tool(session, call.function.name, call.function.arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return f"(Stopped after {MAX_TOOL_ROUNDS} rounds of tool calls without a final answer.)"


async def ask(session, llm, model, messages, tools, question: str) -> None:
    """Answer one question, adding it and the reply to the conversation."""
    start = len(messages)
    messages.append({"role": "user", "content": question})
    try:
        answer = await run_turn(session, llm, model, messages, tools)
    except Exception as e:  # e.g. Ollama not running, or the model call failing
        # Drop this half-finished turn: a tool call without its result would
        # make every later request invalid.
        del messages[start:]
        print(f"\nError: {e}\n")
        return
    print(f"\n{answer}\n")


async def chat(session, llm, model, tools) -> None:
    """Read questions at a > prompt until quit, keeping the conversation history."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("\nAsk about your notes. Type 'reset' to start over, 'quit' to exit.\n")

    while True:
        try:
            # input() blocks, so run it in a thread to keep the event loop
            # (and the MCP connection) free while waiting for you to type.
            line = (await asyncio.to_thread(input, "> ")).strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+D / Ctrl+C
            print()
            return

        if not line:
            continue
        if line.lower() in {"quit", "exit"}:
            return
        if line.lower() == "reset":
            del messages[1:]  # keep only the system prompt
            print("Conversation cleared.\n")
            continue

        await ask(session, llm, model, messages, tools, line)


async def main() -> None:
    question = " ".join(sys.argv[1:])

    # stdio_client starts the server and gives us its stdout (read) and stdin (write).
    # The server's stderr (warnings, sync progress) passes through to this terminal.
    async with stdio_client(SERVER) as (read, write):
        # ClientSession speaks the MCP protocol over those two streams.
        async with ClientSession(read, write) as session:
            # Handshake: exchange protocol versions and capabilities.
            init = await session.initialize()
            print(f"Connected to {init.serverInfo.name} (MCP protocol {init.protocolVersion})")

            # Each tool comes with a name, a description (the function's docstring)
            # and an input schema (JSON Schema built from its type hints).
            tools = (await session.list_tools()).tools
            print(f"\n{len(tools)} tools:")
            for tool in tools:
                print_tool(tool)

            # The chat model doesn't speak MCP; it gets the tools in OpenAI's format.
            openai_tools = [to_openai_tool(t) for t in tools]

            cfg = get_llm_config()
            llm = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key)
            print(f"\nModel: {cfg.model} ({cfg.backend})")

            if question:  # one-shot: answer the command-line question and exit
                messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                print(f"Question: {question}\n")
                await ask(session, llm, cfg.model, messages, openai_tools, question)
            else:
                await chat(session, llm, cfg.model, openai_tools)
    # Leaving the `async with` blocks closes the session and stops the server.


if __name__ == "__main__":
    asyncio.run(main())
