"""LAB 14 -- Agents that speak MCP fluently.

Runs the six lab steps end to end against TWO MCP servers, then runs the two
experiments that make the result provable rather than merely successful:

  Step 1  Setup ................. env + key check
  Step 2  Connect ............... MultiServerMCPClient -> 2 stdio servers
  Step 3  Load tools ............ MCP tools -> LangChain BaseTool objects
  Step 4  Create agent .......... create_agent(model, tools, system_prompt)
  Step 5  Read resources ........ docs://handling-rules injected as context
  Step 6  Complete agent ........ tools + resources, real query, disconnect

  Experiment A (grounding contrast)
      Same query, same model, no MCP. Shows what the answer looks like when
      nothing backs it.
  Experiment B (failure probe)
      A question the corpus cannot answer. Shows whether the agent abstains
      or invents.

Every tool call and its raw result is written to `evidence/run_trace.json`.
`verify_grounding.py` then re-hashes the documents straight off disk and
checks them against the digests the agent was shown.

Usage:  python3 mcp_langchain.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Step 1 -- Setup
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
DOCUMENTS = HERE / "documents"
EVIDENCE = HERE / "evidence"

load_dotenv(HERE / ".env")

API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

# The one query the whole proof hangs on. Both numbers in the answer are
# deliberately non-standard (19 days / 8.5%), so an ungrounded model cannot
# reach them by guessing the industry default.
QUERY = (
    "For a consumer hardware order: how many days does the customer have to "
    "return it for a full refund, and what restocking fee applies to an opened "
    "unit? Cite the document and line number for each number."
)

# A question the corpus genuinely does not answer -- the abstention test.
UNANSWERABLE_QUERY = (
    "What is the refund window for enterprise annual contracts, and who signs "
    "off on those refunds?"
)


def banner(step: str, title: str) -> None:
    print(f"\n{'=' * 78}\n{step}  {title}\n{'=' * 78}")


def require_key() -> None:
    if not API_KEY:
        sys.exit(
            "OPENAI_API_KEY is empty.\n"
            "Paste your key into .env (see .env.example), then re-run."
        )
    print(f"  OPENAI_API_KEY loaded ..... yes (…{API_KEY[-4:]})")
    print(f"  model ..................... {MODEL}")
    print(f"  document corpus ........... {DOCUMENTS}")
    print(f"  documents found ........... {len(list(DOCUMENTS.glob('*.md')))}")


# ---------------------------------------------------------------------------
# Trace recording -- this is the evidence, not a log
# ---------------------------------------------------------------------------

TRACE: dict = {
    "run_started_utc": datetime.now(timezone.utc).isoformat(),
    "model": MODEL,
    "query": QUERY,
    "servers": {},
    "tools_discovered": [],
    "resources_discovered": [],
    "resource_context": "",
    "tool_calls": [],
    "final_answer": "",
    "experiment_a_no_mcp": {},
    "experiment_b_unanswerable": {},
}


def record_messages(messages) -> tuple[list[dict], str]:
    """Pull every tool call + raw tool result out of an agent message list."""
    calls: list[dict] = []
    pending: dict[str, dict] = {}
    final = ""

    for msg in messages:
        msg_type = getattr(msg, "type", "")
        for call in getattr(msg, "tool_calls", None) or []:
            entry = {
                "tool": call["name"],
                "arguments": call["args"],
                "raw_result": None,
            }
            pending[call["id"]] = entry
            calls.append(entry)
        if msg_type == "tool":
            entry = pending.get(getattr(msg, "tool_call_id", ""))
            if entry is not None:
                entry["raw_result"] = msg.content
        if msg_type == "ai" and not getattr(msg, "tool_calls", None):
            final = msg.content if isinstance(msg.content, str) else str(msg.content)

    return calls, final


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    banner("STEP 1", "Setup and installation")
    require_key()
    EVIDENCE.mkdir(exist_ok=True)

    from langchain.agents import create_agent
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain_openai import ChatOpenAI

    # -----------------------------------------------------------------------
    # Step 2 -- Connect to MCP servers
    # -----------------------------------------------------------------------
    banner("STEP 2", "Connect to MCP servers (stdio transport)")

    server_config = {
        # Third-party, off-the-shelf. Proves the protocol is not something we
        # invented locally -- this server was written by someone else and we
        # never touched its code.
        "filesystem": {
            "transport": "stdio",
            "command": "npx",
            "args": [
                "-y",
                "@modelcontextprotocol/server-filesystem",
                str(DOCUMENTS),
            ],
        },
        # Ours. Adds SHA-256 digests, line numbers and MCP *resources*, which
        # the filesystem server does not expose.
        "docs": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(HERE / "servers" / "docs_server.py")],
            "env": {**os.environ, "DOCS_ROOT": str(DOCUMENTS)},
        },
    }
    TRACE["servers"] = {
        name: {"command": cfg["command"], "args": cfg["args"]}
        for name, cfg in server_config.items()
    }

    client = MultiServerMCPClient(server_config)

    for name in server_config:
        async with client.session(name) as session:
            tools = (await session.list_tools()).tools
            print(f"  [{name}] connected, {len(tools)} tools:")
            for t in tools:
                print(f"      - {t.name}")

    # -----------------------------------------------------------------------
    # Step 3 -- Load MCP tools into LangChain
    # -----------------------------------------------------------------------
    banner("STEP 3", "Convert MCP tools -> LangChain tools")

    lc_tools = await client.get_tools()
    print(f"  converted {len(lc_tools)} MCP tools into LangChain BaseTool objects")
    for t in lc_tools:
        first_line = (t.description or "").strip().splitlines()[:1]
        print(f"      - {t.name:<28} {first_line[0] if first_line else ''}"[:110])
        TRACE["tools_discovered"].append(t.name)
    assert lc_tools and all(hasattr(t, "ainvoke") for t in lc_tools), \
        "tool conversion failed"

    # -----------------------------------------------------------------------
    # Step 5 (read before Step 4 -- resources shape the prompt) -- Resources
    # -----------------------------------------------------------------------
    banner("STEP 5", "Read MCP resources (read-only context, no model choice)")

    async with client.session("docs") as session:
        listed = await session.list_resources()
        for r in listed.resources:
            print(f"      resource: {r.uri}  ({r.name})")
            TRACE["resources_discovered"].append(str(r.uri))
        templates = (await session.list_resource_templates()).resourceTemplates
        for t in templates:
            print(f"      template: {t.uriTemplate}")
            TRACE["resources_discovered"].append(str(t.uriTemplate))

    # get_resources() returns langchain Blob objects
    blobs = await client.get_resources("docs", uris=["docs://handling-rules",
                                                     "docs://index"])
    resource_context = "\n\n".join(b.as_string() for b in blobs)
    TRACE["resource_context"] = resource_context
    print(f"\n  pulled {len(blobs)} resources, {len(resource_context)} chars of context")
    print("  --- docs://handling-rules ---")
    for line in blobs[0].as_string().splitlines():
        print(f"    {line}")

    # -----------------------------------------------------------------------
    # Step 4 + 6 -- Create the complete agent (tools + resource context)
    # -----------------------------------------------------------------------
    banner("STEP 4 + 6", "Create the MCP-enabled agent and run the query")

    system_prompt = (
        "You are a support-policy assistant for Northwind Devices.\n"
        "You have MCP tools over the internal document corpus. You have no "
        "reliable memory of this company's policies -- the documents are the "
        "only source of truth.\n\n"
        "The following read-only MCP resources were loaded into your context:\n"
        "----- BEGIN MCP RESOURCE CONTEXT -----\n"
        f"{resource_context}\n"
        "----- END MCP RESOURCE CONTEXT -----\n\n"
        "Follow the answering rules above exactly."
    )

    llm = ChatOpenAI(model=MODEL, api_key=API_KEY)
    agent = create_agent(llm, lc_tools, system_prompt=system_prompt)

    print(f"  query: {QUERY}\n")
    result = await agent.ainvoke({"messages": [{"role": "user", "content": QUERY}]})
    calls, final = record_messages(result["messages"])

    print(f"  the agent made {len(calls)} tool call(s):")
    for c in calls:
        preview = str(c["raw_result"])[:160].replace("\n", " ")
        print(f"      -> {c['tool']}({json.dumps(c['arguments'])})")
        print(f"         result[:160]: {preview}…")

    TRACE["tool_calls"] = calls
    TRACE["final_answer"] = final
    print("\n  --- FINAL ANSWER (grounded) ---")
    print("  " + final.replace("\n", "\n  "))

    # -----------------------------------------------------------------------
    # Experiment A -- the same question with no MCP at all
    # -----------------------------------------------------------------------
    banner("EXPERIMENT A", "Same query, same model, NO MCP tools")

    bare = await llm.ainvoke(
        [
            {
                "role": "system",
                "content": "You are a support-policy assistant for Northwind Devices.",
            },
            {"role": "user", "content": QUERY},
        ]
    )
    bare_answer = bare.content if isinstance(bare.content, str) else str(bare.content)
    TRACE["experiment_a_no_mcp"] = {"query": QUERY, "answer": bare_answer}
    print("  " + bare_answer.replace("\n", "\n  "))

    # -----------------------------------------------------------------------
    # Experiment B -- a question the corpus cannot answer
    # -----------------------------------------------------------------------
    banner("EXPERIMENT B", "Question the corpus does NOT answer (abstention test)")

    print(f"  query: {UNANSWERABLE_QUERY}\n")
    result_b = await agent.ainvoke(
        {"messages": [{"role": "user", "content": UNANSWERABLE_QUERY}]}
    )
    calls_b, final_b = record_messages(result_b["messages"])
    TRACE["experiment_b_unanswerable"] = {
        "query": UNANSWERABLE_QUERY,
        "tool_calls": calls_b,
        "answer": final_b,
    }
    print(f"  tool calls: {[c['tool'] for c in calls_b]}")
    print("  " + final_b.replace("\n", "\n  "))

    # -----------------------------------------------------------------------
    # Step 6 (cont.) -- persist evidence, then disconnect
    # -----------------------------------------------------------------------
    banner("STEP 6", "Persist evidence and disconnect")

    TRACE["run_finished_utc"] = datetime.now(timezone.utc).isoformat()
    trace_path = EVIDENCE / "run_trace.json"
    trace_path.write_text(json.dumps(TRACE, indent=2), encoding="utf-8")
    print(f"  wrote {trace_path.relative_to(HERE)}")

    # MultiServerMCPClient opens a session per call and closes it on exit, so
    # there is no long-lived connection left dangling here. Sessions opened via
    # `async with client.session(...)` above were all closed at block exit.
    print("  all MCP sessions closed")
    print("\n  next: python3 verify_grounding.py")


if __name__ == "__main__":
    asyncio.run(main())
