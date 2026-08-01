# Lab Proof — Agents that Speak MCP Fluently

**Author:** Kimia Asgari · **Date:** 2026-08-02 · **Model:** `gpt-4o-mini`
**Stack:** LangChain 1.3.14 · langchain-mcp-adapters 0.3.1 · mcp 1.29.0 · Python 3.14

> **The claim I am proving:** the agent's answer came from a specific line of a
> specific file, and you can re-derive that yourself without trusting me, the
> agent, or the LLM.

---

## 1. What I built

Two MCP servers behind one LangChain agent, plus an offline verifier that
re-checks the answer against the files on disk.

```
                    ┌──────────────────────────────────────┐
                    │  LangChain agent (create_agent)      │
                    │  gpt-4o-mini + 17 MCP tools          │
                    └───────────────┬──────────────────────┘
                                    │ MultiServerMCPClient (stdio)
                  ┌─────────────────┴──────────────────┐
                  ▼                                    ▼
   ┌──────────────────────────────┐    ┌──────────────────────────────────┐
   │ filesystem (third-party)     │    │ docs (mine, servers/docs_server) │
   │ @modelcontextprotocol/       │    │ TOOLS      list_documents        │
   │ server-filesystem            │    │            read_document         │
   │ 14 tools, NO resources       │    │            search_documents      │
   │ returns bare text            │    │ RESOURCES  docs://index          │
   └──────────────────────────────┘    │            docs://handling-rules │
                                       │            docs://document/{name}│
                                       │ every read carries a SHA-256     │
                                       └──────────────────────────────────┘
                                    │
                                    ▼
                       evidence/run_trace.json
                                    │
                                    ▼
                    verify_grounding.py  ── no LLM, no MCP,
                                            re-hashes files off disk
```

**Why two servers.** The official filesystem server proves this is a real
protocol and not something I hand-rolled — I never touched its code, and its 14
tools loaded into LangChain untouched. But it exposes **no resources**, and its
`read_text_file` returns bare text. Bare text is unauditable: once it is in the
context window you cannot tell whether the model quoted it or reconstructed it
from memory. So I wrote a second server that returns a **SHA-256 digest and
1-indexed line numbers with every read**. That digest is what makes the proof
checkable after the fact.

| Type | What it is | Who decides | Here |
|---|---|---|---|
| **Tool** | an action the agent performs | the **model**, at run time | `read_document`, `search_documents` |
| **Resource** | read-only context | the **developer**, before the run | `docs://handling-rules`, `docs://index` |

`docs://handling-rules` is the answering contract (cite `<doc>:<line>`, never
answer policy from prior knowledge, abstain if absent). It is a **resource, not
a tool** — the agent never chooses to load it; my code pulls it at
[mcp_langchain.py:213-216](mcp_langchain.py#L213-L216) and injects it into the
system prompt at [mcp_langchain.py:230-236](mcp_langchain.py#L230-L236).

**Files:** [mcp_langchain.py](mcp_langchain.py) (steps 1–6) ·
[servers/docs_server.py](servers/docs_server.py) (custom MCP server) ·
[verify_grounding.py](verify_grounding.py) (offline verifier) ·
[documents/](documents/) (3-file corpus) · [evidence/](evidence/) (raw traces)

Reproduce: `pip install -r requirements.txt`, put a key in `.env`, then
`python3 mcp_langchain.py && python3 verify_grounding.py`.

---

## 2. The query

```
For a consumer hardware order: how many days does the customer have to return
it for a full refund, and what restocking fee applies to an opened unit?
Cite the document and line number for each number.
```

The corpus answers this with **19 calendar days** and **8.5%**. Both numbers are
deliberately non-standard. The industry defaults are 30 days and 15%, so a model
answering from prior knowledge cannot reach 19 and 8.5 by luck — **the numbers
themselves are the grounding signal.**

---

## 3. Tool evidence

Four tool calls, verbatim from
[evidence/run_trace.json](evidence/run_trace.json):

| # | Tool | Arguments | Result |
|---|---|---|---|
| 1 | `search_documents` | `{"pattern": "refund window\|return it for a full refund\|days to return"}` | 1 match |
| 2 | `search_documents` | `{"pattern": "restocking fee\|opened unit"}` | 3 matches |
| 3 | `read_document` | `{"name": "refund_policy.md"}` | full file + digest |
| 4 | `read_document` | `{"name": "refund_policy.md"}` | full file + digest |

The decisive tool output (trimmed to the two cited lines):

```json
{
  "name": "refund_policy.md",
  "bytes": 1219,
  "sha256": "fe4a9b34f47e53932eb5e746b01e33558d1dd540cd91bcc05f62a36c30e8176f",
  "lines": [
    { "line": 13, "text": "**19 calendar days** of delivery. The window is measured from the carrier" },
    { "line": 18, "text": "Opened units are subject to a restocking fee of **8.5%** of the item price." }
  ]
}
```

**Check it yourself** — this is the whole point:

```console
$ shasum -a 256 documents/refund_policy.md
fe4a9b34f47e53932eb5e746b01e33558d1dd540cd91bcc05f62a36c30e8176f

$ sed -n '13p;18p' documents/refund_policy.md
**19 calendar days** of delivery. The window is measured from the carrier
Opened units are subject to a restocking fee of **8.5%** of the item price.
```

The digest in the trace equals the digest of the file on disk. The agent was
shown exactly this content, not a paraphrase of it.

---

## 4. Final answer

> Customers have **19 calendar days** to return consumer hardware orders for a
> full refund. This period is measured from the carrier delivery scan, not the
> order date. This information is sourced from the Refund Policy document,
> specifically line 13:
>
> - **Refund window**: "Consumer hardware orders may be returned for a full
>   refund within **19 calendar days** of delivery." (refund_policy.md:13)
>
> For opened units, a restocking fee of **8.5%** of the item price applies.
> This detail is found in line 18 of the same document:
>
> - **Restocking fee**: "Opened units are subject to a restocking fee of
>   **8.5%** of the item price." (refund_policy.md:18)

### Verification (`python3 verify_grounding.py`, no LLM involved)

```
[PASS] CHECK 1  agent used MCP tools rather than its own memory
       4 tool call(s): ['search_documents', 'search_documents', 'read_document', 'read_document']
[PASS] CHECK 2  every digest the agent saw re-hashes to a file on disk
       1 distinct digest(s) in tool output; matched: ['refund_policy.md']
[PASS] CHECK 3  every citation resolves to a real line the agent was shown
       refund_policy.md:13 -> '**19 calendar days** of delivery. The window is measured from the carr' (in tool output);
       refund_policy.md:18 -> 'Opened units are subject to a restocking fee of **8.5%** of the item p' (in tool output)
[PASS] CHECK 4  load-bearing numbers appear verbatim in the source document
       '19': in answer=True, in refund_policy.md at line(s) [13]; '8.5': in answer=True, in refund_policy.md at line(s) [18]

RESULT: 4/4 checks passed -- ANSWER IS GROUNDED
```

### The control: same model, same query, no MCP

From Experiment A in the same run — no tools attached:

> For a consumer hardware order, the customer has **30 days** to return it for a
> full refund. This information can be found in the policy document at **line
> 12**. Additionally, there is a restocking fee of **15%** that applies to an
> opened unit, which is mentioned in the document at **line 15**.

Both numbers wrong (the industry defaults). **And it invented citations** — it
named line numbers for a document it never opened. Neither citation supports what
it attributed: line 15 is blank, and while line 12 does fall inside the
refund-window sentence, that sentence says 19 days, not 30. The one
plausible-looking citation is a coincidence, which is worse than a clean miss —
a reviewer spot-checking it would find a line that *looks* topically right.
Same model, same prompt, same confident tone. The only difference is MCP.

This is the lab's thesis in one comparison: MCP did not make the model smarter.
It made it *capable* of touching the file — and made the difference *auditable*.

---

## 5. Limitations and failures found

I ran this three times. The first two runs failed, and the second failure is the
one worth submitting. All three traces are preserved in [evidence/](evidence/).

### Failure 1 — natural-language regex, then false abstention
*Trace: [`run_trace_v1_search_failure.json`](evidence/run_trace_v1_search_failure.json)*

The agent passed a sentence to a line-oriented regex tool:

```
search_documents(pattern="days to return for a full refund")  -> 0 matches
search_documents(pattern="restocking fee for opened unit")    -> 0 matches
Answer: "NOT IN CORPUS -- searched documents: refund_policy.md."
```

The answer sat one `read_document` call away and the agent never made it. Note
how dangerous this failure is: abstention *looks* like good grounded behaviour.
A reviewer skimming for hallucinations would approve it. The tool description
said "a Python regular expression" — technically true, useless in practice.

**Fix:** rewrote the description with GOOD/BAD examples, and made a zero-match
result return a `hint` telling the model that no match ≠ absent, plus the list of
available documents ([servers/docs_server.py:98-145](servers/docs_server.py#L98-L145)).
*Lesson: a tool result is a prompt. An empty result should carry its own next step.*

### Failure 2 — correctly cited, verifiably real, and wrong ⭐
*Trace: [`run_trace_v2_wrong_line_citation.json`](evidence/run_trace_v2_wrong_line_citation.json)*

With search fixed, the agent answered:

> Customers have **6 business days** to return consumer hardware orders for a
> full refund … "6 business days of the return arriving at the warehouse."
> (document: refund_policy.md, line 38).

Line 38 is real. The quote is exact, character for character. The digest checks
out. **And the answer is wrong** — line 38 sits under `## Processing time` and
describes how fast a refund is *paid out*, not how long a customer has to
*return* an item. The agent matched on `refund` among 16 search hits and grabbed
a context-stripped line fragment.

The verifier's verdict on this wrong answer:

```
[PASS] CHECK 1  agent used MCP tools rather than its own memory
[PASS] CHECK 2  every digest the agent saw re-hashes to a file on disk
[PASS] CHECK 3  every citation resolves to a real line the agent was shown
[FAIL] CHECK 4  load-bearing numbers appear verbatim in the source document
       '19': in answer=False, in refund_policy.md at line(s) [13]
RESULT: 3/4 checks passed -- GROUNDING NOT PROVEN
```

**Three of four grounding checks passed on a wrong answer.** That is the most
important line in this document.

> **Where the system produces a plausible but unsupported answer:** in the gap
> between *provenance* and *correctness*. Hashes and citation-resolution prove
> the text came from the file. They say nothing about whether that line answers
> the question asked. A snippet-level retrieval tool hands the model lines
> stripped of the headings that give them meaning, and a citation-shaped wrong
> answer is *harder* to catch than an obvious hallucination — it survives every
> automated check that does not already know the right answer.
>
> Note what caught it: CHECK 4, the only check with an independently specified
> ground truth (`LOAD_BEARING = {"19": ..., "8.5": ...}` at
> [verify_grounding.py:34](verify_grounding.py#L34)). That does not generalise —
> if I knew the answer in advance I would not need the agent. **Automated
> verification bounds provenance, not truth.**

**Fix:** made `read_document` mandatory before citing, since search returns
"a LEAD, not an answer" ([servers/docs_server.py:170-174](servers/docs_server.py#L170-L174)).
Run 3 then produced 19 / line 13 and passed 4/4.

### Remaining limitations, unfixed

1. **Abstention is still weak.** Experiment B asked about enterprise refund
   windows, which the corpus genuinely does not cover. The agent correctly found
   that enterprise contracts are governed by the MSA, but instead of the required
   `NOT IN CORPUS` reply it volunteered the *consumer* 19-day window and the
   approval thresholds. Every fact it gave was grounded and true; none of it
   answered the question. Grounded-but-off-target is the failure mode that
   survives when hallucination is fixed.
2. **Digest verification is time-of-check, not time-of-use.** `verify_grounding.py`
   re-hashes at verification time. Edit the file between run and verify and CHECK 2
   fails loudly (good) — but a trace with no digests at all would pass CHECK 2
   vacuously if `reported` were empty. I guard that with `bool(reported)`; a real
   system would pin the digest at read time and store it out of band.
3. **17 tools is too many.** The filesystem server contributes `write_file`,
   `edit_file` and `move_file` to a read-only task. Nothing stopped the agent from
   modifying the corpus it was citing. Production: restrict the tool list, or
   mount the corpus read-only.
4. **Single-model, single-run.** `gpt-4o-mini` at default temperature. The three
   runs above differ in server design, not just sampling, but I did not run
   repeated trials to separate the two.

---

## 6. What I'd take to production

Rank order, from what this lab actually demonstrated:

1. **Make tool outputs self-describing.** Line numbers and digests cost nothing
   at write time and are the only reason any of this is checkable later.
2. **Treat tool descriptions as prompt engineering.** Failure 1 was a docstring
   bug, not a model bug.
3. **Make empty results actionable.** "0 results" invites false abstention.
4. **Separate provenance checks from correctness checks, and never let the first
   masquerade as the second.** A green check on a wrong answer is worse than no
   check at all.
