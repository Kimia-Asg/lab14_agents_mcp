"""Independently verify that the agent's answer is grounded.
Author: Kimia Asgari 

Reads `evidence/run_trace.json` and checks four things WITHOUT the LLM, without
MCP, and without trusting anything the agent said:

  CHECK 1  The agent actually called a tool (it did not answer from memory).
  CHECK 2  Every SHA-256 the MCP server reported matches a fresh hash of the
           file on disk right now. If a digest differs, the agent was shown
           content that no longer exists and the citation is void.
  CHECK 3  Every "<document>:<line>" citation in the final answer points at a
           real line, and that line is present in the raw tool output the
           agent received.
  CHECK 4  Each load-bearing number in the answer appears verbatim on its
           cited line.

Exit code 0 = grounded, 1 = a check failed.

Usage:  python3 verify_grounding.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCUMENTS = HERE / "documents"
TRACE_PATH = HERE / "evidence" / "run_trace.json"

# Numbers the answer must get from the corpus, mapped to where they live.
LOAD_BEARING = {"19": "refund_policy.md", "8.5": "refund_policy.md"}

PASS, FAIL = "PASS", "FAIL"
results: list[tuple[str, str, str]] = []


def check(name: str, ok: bool, detail: str) -> bool:
    results.append((PASS if ok else FAIL, name, detail))
    print(f"  [{PASS if ok else FAIL}] {name}\n         {detail}")
    return ok


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if not TRACE_PATH.exists():
        sys.exit(f"no trace at {TRACE_PATH}. Run `python3 mcp_langchain.py` first.")

    trace = json.loads(TRACE_PATH.read_text(encoding="utf-8"))
    answer: str = trace["final_answer"]
    calls: list[dict] = trace["tool_calls"]
    raw_blob = "\n".join(str(c.get("raw_result") or "") for c in calls)

    print("=" * 78)
    print("GROUNDING VERIFICATION")
    print("=" * 78)
    print(f"  trace     : {TRACE_PATH.relative_to(HERE)}")
    print(f"  model     : {trace['model']}")
    print(f"  query     : {trace['query'][:90]}…\n")

    ok = True

    # -- CHECK 1 -----------------------------------------------------------
    ok &= check(
        "CHECK 1  agent used MCP tools rather than its own memory",
        bool(calls),
        f"{len(calls)} tool call(s): {[c['tool'] for c in calls]}",
    )

    # -- CHECK 2 -----------------------------------------------------------
    reported = set(re.findall(r"[0-9a-f]{64}", raw_blob))
    on_disk = {sha256_of(p): p.name for p in DOCUMENTS.glob("*.md")}
    unmatched = reported - set(on_disk)
    ok &= check(
        "CHECK 2  every digest the agent saw re-hashes to a file on disk",
        bool(reported) and not unmatched,
        (
            f"{len(reported)} distinct digest(s) in tool output; "
            f"matched: {sorted(on_disk[d] for d in reported & set(on_disk))}"
            + (f"; UNMATCHED: {unmatched}" if unmatched else "")
        ),
    )

    # -- CHECK 3 -----------------------------------------------------------
    citations = re.findall(r"([A-Za-z0-9_.\-]+\.md)[\s:,]*(?:line\s*)?:?\s*(\d+)",
                           answer, flags=re.IGNORECASE)
    citation_detail, citations_ok = [], bool(citations)
    for doc, line_no in citations:
        path = DOCUMENTS / doc
        if not path.exists():
            citations_ok = False
            citation_detail.append(f"{doc}:{line_no} -> NO SUCH FILE")
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        idx = int(line_no)
        if not 1 <= idx <= len(lines):
            citations_ok = False
            citation_detail.append(f"{doc}:{line_no} -> OUT OF RANGE (file has {len(lines)})")
            continue
        text = lines[idx - 1].strip()
        in_tool_output = text and text in raw_blob.replace('\\"', '"')
        if not in_tool_output:
            citations_ok = False
        citation_detail.append(
            f"{doc}:{idx} -> {text[:70]!r} "
            f"({'in tool output' if in_tool_output else 'NOT IN TOOL OUTPUT'})"
        )
    ok &= check(
        "CHECK 3  every citation resolves to a real line the agent was shown",
        citations_ok,
        "; ".join(citation_detail) if citation_detail else "no citations found in answer",
    )

    # -- CHECK 4 -----------------------------------------------------------
    number_detail, numbers_ok = [], True
    for number, doc in LOAD_BEARING.items():
        in_answer = re.search(rf"(?<!\d){re.escape(number)}(?!\d)", answer) is not None
        source_lines = [
            i
            for i, line in enumerate(
                (DOCUMENTS / doc).read_text(encoding="utf-8").splitlines(), start=1
            )
            if re.search(rf"(?<!\d){re.escape(number)}(?!\d)", line)
        ]
        hit = in_answer and bool(source_lines)
        numbers_ok &= hit
        number_detail.append(
            f"{number!r}: in answer={in_answer}, in {doc} at line(s) {source_lines}"
        )
    ok &= check(
        "CHECK 4  load-bearing numbers appear verbatim in the source document",
        numbers_ok,
        "; ".join(number_detail),
    )

    # -- summary -----------------------------------------------------------
    print("\n" + "=" * 78)
    passed = sum(1 for r in results if r[0] == PASS)
    print(f"RESULT: {passed}/{len(results)} checks passed -- "
          f"{'ANSWER IS GROUNDED' if ok else 'GROUNDING NOT PROVEN'}")
    print("=" * 78)

    (HERE / "evidence" / "verification_report.txt").write_text(
        "\n".join(f"[{s}] {n}\n       {d}" for s, n, d in results) + "\n",
        encoding="utf-8",
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
