"""Render a conversation from a trace file as Markdown for MEMORY.md (Step 2 examples).

    python scripts/memory_examples.py traces/G19_M3+A2_dev_s13_<time>.jsonl DEV-T4-0061 [more session ids]

For each turn it prints the user message, what memory_write stored (from the memory_write span),
and for the last turn what memory_read put in the prompt, the retrieval query, the retrieved ids,
the cite_check flags and the final answer, all copied from the spans.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict


def fmt_item(it: dict) -> str:
    op, rel = it.get("op"), it.get("rel", "")
    if op == "supersede":
        what = it.get("id") or it.get("date") or it.get("old", "")
        return f"SUPERSEDE {rel} `{what}` (from turn {it.get('turn_of_old', '?')})" if rel == "states" else \
            f"SUPERSEDE {rel} `{what}`"
    val = it.get("id") or it.get("date") or it.get("topic") or it.get("case") or it.get("fact", "")
    extra = f" source={it['source']}" if it.get("source") else ""
    extra += f" corrects turn {it['corrects_turn']}" if it.get("corrects_turn") else ""
    return f"{rel} `{str(val)[:90]}`{extra}"


def main(argv=None):
    argv = argv or sys.argv[1:]
    path, sessions = argv[0], argv[1:]
    turns = defaultdict(dict)
    by_trace = defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        s = json.loads(line)
        by_trace[s["trace_id"]][s["name"]] = s["attributes"]
    for t in by_trace.values():
        root = t.get("turn")
        if root and root["session_id"] in sessions:
            turns[root["session_id"]][int(root["turn"])] = t
    for sid in sessions:
        print(f"**Session `{sid}`** (trace `{path.split('/')[-1].split(chr(92))[-1]}`)\n")
        print("| Turn | User says | memory_write stored |")
        print("| --- | --- | --- |")
        last = max(turns[sid])
        for n in sorted(turns[sid]):
            t = turns[sid][n]
            items = t["memory_write"].get("items") or []
            stored = "<br>".join(fmt_item(i) for i in items) or "(nothing: no new fact)"
            print(f"| {n} | {t['turn']['user_msg']} | {stored} |")
        t = turns[sid][last]
        ans = t["turn"].get("answer") or {}
        print(f"\nmemory_read before turn {last} ({t['memory_read'].get('mem_tokens')} tokens):\n")
        print("```text\n" + (t["memory_read"].get("text") or "(empty)") + "\n```\n")
        print(f"- retrieval query: `{t['retrieve'].get('query', '')[:300]}`")
        print(f"- retrieved: {t['retrieve'].get('doc_ids')}")
        cc = t.get("cite_check", {})
        print(f"- cite_check: action `{cc.get('action')}`, dropped {cc.get('dropped', [])}, recovered {cc.get('recovered', [])}")
        print(f"- final answer: \"{ans.get('answer', '')}\" citations {ans.get('citations')} abstain {ans.get('abstain')}\n")


if __name__ == "__main__":
    main()
