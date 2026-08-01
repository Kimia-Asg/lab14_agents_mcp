"""Custom MCP server: evidence-grade document access.

Why this exists alongside the official filesystem server:

* The official `@modelcontextprotocol/server-filesystem` exposes TOOLS but no
  RESOURCES, and its `read_text_file` returns bare text. Bare text cannot be
  audited later -- you cannot tell whether the model quoted the file or
  paraphrased it from memory.
* This server returns, with every read, the file's SHA-256 digest, byte size
  and 1-indexed line numbers. A reviewer can re-hash the file on disk and
  prove the agent saw exactly that content. See `verify_grounding.py`.
* It also exposes RESOURCES, so Step 5 of the lab has something real to read.

Transport: stdio. Launched by the client as `python3 servers/docs_server.py`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from mcp.server.fastmcp import FastMCP

# The sandbox. Every path is resolved and checked against this root, so the
# server cannot be talked into reading /etc/passwd.
DOCS_ROOT = Path(
    os.environ.get("DOCS_ROOT", Path(__file__).resolve().parent.parent / "documents")
).resolve()

mcp = FastMCP("northwind-docs")


def _safe_path(name: str) -> Path:
    """Resolve `name` inside DOCS_ROOT or raise. Blocks ../ traversal."""
    candidate = (DOCS_ROOT / name).resolve()
    if candidate != DOCS_ROOT and DOCS_ROOT not in candidate.parents:
        raise ValueError(f"path escapes the document sandbox: {name!r}")
    if not candidate.is_file():
        raise ValueError(f"no such document: {name!r}")
    return candidate


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# TOOLS -- things the agent can DO (model chooses when to call these)
# --------------------------------------------------------------------------


@mcp.tool()
def list_documents() -> str:
    """List every document in the corpus with its size and SHA-256 digest.

    Use this first to discover what documents exist before reading one.
    """
    entries = [
        {
            "name": p.name,
            "bytes": p.stat().st_size,
            "sha256": _digest(p),
        }
        for p in sorted(DOCS_ROOT.glob("*.md"))
    ]
    return json.dumps({"root": str(DOCS_ROOT), "documents": entries}, indent=2)


@mcp.tool()
def read_document(name: str) -> str:
    """Read one document and return it with per-line numbers plus a SHA-256.

    Returns JSON with `sha256`, `bytes` and `lines` (a list of
    `{"line": <1-indexed int>, "text": <str>}`). ALWAYS cite the document name
    and the line number when you use this content in an answer.

    Args:
        name: file name inside the corpus, e.g. "refund_policy.md".
    """
    path = _safe_path(name)
    text = path.read_text(encoding="utf-8")
    payload = {
        "name": path.name,
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": _digest(path),
        "lines": [
            {"line": i, "text": line}
            for i, line in enumerate(text.splitlines(), start=1)
        ],
    }
    return json.dumps(payload, indent=2)


@mcp.tool()
def search_documents(pattern: str) -> str:
    """Case-insensitive REGEX search across the corpus. Matches single lines.

    Pass a short keyword or an alternation of keywords -- NOT a sentence or a
    question. The pattern is matched against one line at a time, so a natural
    language phrase will almost always return zero matches.

        GOOD: "restocking"      GOOD: "refund window|calendar days"
        BAD:  "how many days does a customer have to return an item"

    Returns every match as `{"document", "line", "text", "sha256"}` so a hit
    can be cited precisely.

    Zero matches means THIS PATTERN did not match -- it does NOT mean the fact
    is absent from the corpus. On zero matches, retry with a broader keyword or
    call `read_document` and read the file yourself.

    Args:
        pattern: a Python regular expression, e.g. "restocking|refund window".
    """
    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        return json.dumps({"error": f"invalid regex: {exc}"})

    hits = []
    for p in sorted(DOCS_ROOT.glob("*.md")):
        sha = _digest(p)
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if rx.search(line):
                hits.append(
                    {"document": p.name, "line": i, "text": line.strip(), "sha256": sha}
                )

    payload = {"pattern": pattern, "match_count": len(hits), "matches": hits}

    # A bare "0 results" invites the model to conclude the corpus is empty on
    # the subject. Make the empty result carry its own next step instead.
    if not hits:
        payload["hint"] = (
            "No line matched this pattern. This is NOT evidence that the corpus "
            "lacks the answer -- multi-word phrases rarely match a single line. "
            "Retry with one keyword, or call read_document on a likely file. "
            "You have NOT searched the corpus until you have read the candidate "
            "documents."
        )
        payload["available_documents"] = [p.name for p in sorted(DOCS_ROOT.glob("*.md"))]

    return json.dumps(payload, indent=2)


# --------------------------------------------------------------------------
# RESOURCES -- things the agent can KNOW (read-only context, no model choice)
# --------------------------------------------------------------------------


@mcp.resource("docs://index")
def index_resource() -> str:
    """Manifest of the corpus: names, sizes, digests. Read-only context."""
    return list_documents()


@mcp.resource("docs://handling-rules")
def handling_rules_resource() -> str:
    """The answering contract the agent must follow. Not a tool -- pure context."""
    return (
        "ANSWERING RULES (source: docs://handling-rules)\n"
        "1. Every factual claim about company policy MUST come from a tool call\n"
        "   against the document corpus. Never answer policy questions from\n"
        "   prior knowledge or general industry norms.\n"
        "2. Cite each claim as <document>:<line>.\n"
        "3. search_documents returns single lines stripped of their context. A\n"
        "   matching line is a LEAD, not an answer. Before you cite any line you\n"
        "   MUST call read_document on that document and check the section\n"
        "   heading the line sits under. A line about how fast a refund is paid\n"
        "   out is not an answer about how long a customer has to return an item.\n"
        "4. Quote the numbers exactly as written in the document. Do not round,\n"
        "   convert units, or 'correct' a value that looks unusual.\n"
        "5. A zero-match search is NOT proof of absence. Before you may claim\n"
        "   the corpus lacks an answer, you must have called read_document on\n"
        "   every document whose name is plausibly related to the question.\n"
        "6. If the corpus genuinely does not contain the answer, reply exactly:\n"
        "   NOT IN CORPUS -- followed by which documents you READ (not merely\n"
        "   searched). Do not substitute a plausible industry-standard value.\n"
    )


@mcp.resource("docs://document/{name}")
def document_resource(name: str) -> str:
    """Raw text of one document, addressed by URI (e.g. docs://document/refund_policy.md)."""
    return _safe_path(name).read_text(encoding="utf-8")


if __name__ == "__main__":
    mcp.run(transport="stdio")
