# Lab 14 — Agents that Speak MCP Fluently

**Reviewers: start at [lab_proof.md](lab_proof.md).** This file is setup only.

A LangChain agent wired to two MCP servers over stdio, answering a policy
question, plus an offline verifier that proves the answer came from a specific
line of a specific file.

## Run it

```bash
pip install -r requirements.txt     # needs Node.js for the filesystem server
cp .env.example .env                # then paste your OpenAI key into .env
python3 mcp_langchain.py            # steps 1-6 + both experiments
python3 verify_grounding.py         # offline check; exit 0 = grounded
```

Only `OPENAI_API_KEY` is required. Both MCP servers are local and unauthenticated.
The agent runs on `gpt-4o-mini`; override with `OPENAI_MODEL` in `.env`.

## Layout

| Path | What it is |
|---|---|
| [lab_proof.md](lab_proof.md) | **the deliverable** — query, evidence, answer, failures |
| [mcp_langchain.py](mcp_langchain.py) | lab steps 1–6, plus the no-MCP control and the abstention probe |
| [servers/docs_server.py](servers/docs_server.py) | custom MCP server — 3 tools, 3 resources, SHA-256 on every read |
| [verify_grounding.py](verify_grounding.py) | 4 grounding checks; no LLM, no MCP |
| [documents/](documents/) | 3-file corpus the agent reads |
| [evidence/](evidence/) | raw traces for all three runs (two failed, one passed) |

## Note on dependencies

`mcp` is pinned to `<2`. Version 2.0 removed `mcp.shared.context.RequestContext`,
which `langchain-mcp-adapters` 0.3.x imports at module load — installing both
latest gives an `ImportError` before any of your code runs.
