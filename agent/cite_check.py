"""Runtime citation monitor (Step 4, item 2) — group G19 policy: NORMALISE, DROP, RECOVER.

The agent calls check() in the cite_check node, after generation and before memory_write.
`allowed_ids` holds every document id the bot saw this turn (retrieved + memory).

Policy, in order:
  1. Normalise: the model sometimes writes ids in a near-miss format ("PPC 302",
     "Section 302 PPC", "ppc-302", "[SHC-100015#2]"). A citation that becomes an allowed id
     after normalisation is rewritten to that id.
  2. Drop: a citation that does not exist in the corpus, or that the bot never saw this
     turn (not retrieved and not in memory), is removed from the answer and reported in
     the trace (`dropped`). It cannot be grounded, so keeping it can only lower citation
     precision and mislead the user.
  3. Recover: if the answer is not a refusal and its own text names a section ("section 379
     of the Pakistan Penal Code") whose id WAS retrieved this turn but is missing from
     `citations`, that id is added (`recovered`). The answer already relies on it.

We never block the whole answer: an ungrounded citation next to a correct answer is a
citation error, not a reason to turn a right answer into "I am not sure".
The flags returned here are written to the cite_check span of every trace.
"""
from __future__ import annotations

import re

from harness.answer import Answer

_ACTS = {
    "PPC": r"pakistan penal code|penal code|p\.?p\.?c",
    "CPC": r"code of civil procedure|civil procedure code|c\.?p\.?c",
    "CA": r"contract act",
    "LA": r"limitation act",
    "SRA": r"specific relief act",
    "TPA": r"transfer of property act",
    "AA": r"arms act",
}
_ID_LIKE = re.compile(r"^\s*\[?\s*(?:section|sec\.?|s\.)?\s*([A-Za-z]{1,4})\s*[-_ ]?\s*(\d{1,4}[A-Za-z]{0,2})\s*\]?\s*$", re.I)
_SECTION_ACT = re.compile(r"(?:section|sec\.?|s\.)\s*(\d{1,4}[A-Za-z]{0,2})\b(?:\s*\(\w{1,4}\))?\s*(?:of|under|in)?\s*(?:the\s+)?"
                          r"(" + "|".join(_ACTS.values()) + r")", re.I)
_ACT_SECTION = re.compile(r"(" + "|".join(_ACTS.values()) + r")\s*,?\s*(?:\d{4}\s*,?\s*)?(?:section|sec\.?|s\.)\s*"
                          r"(\d{1,4}[A-Za-z]{0,2})\b", re.I)


def _act_code(name: str) -> str | None:
    for code, pat in _ACTS.items():
        if re.fullmatch(pat, name.strip(), re.I) or re.search(pat, name, re.I):
            return code
    return None


def normalise(cite: str, allowed: set[str], corpus) -> str:
    """Map a near-miss id format onto a real id. Returns the input unchanged when unsure."""
    c = cite.strip().strip("[]").split("#")[0].strip()
    if c in allowed or corpus.exists(c):
        return c
    up = c.upper()
    if up in allowed or corpus.exists(up):
        return up
    m = _ID_LIKE.match(c)
    if m:
        cand = f"{m.group(1).upper()}-{m.group(2).upper()}"
        if cand in allowed or corpus.exists(cand):
            return cand
    m = _SECTION_ACT.search(c) or _ACT_SECTION.search(c)
    if m:
        num, act = (m.group(1), m.group(2)) if m.re is _SECTION_ACT else (m.group(2), m.group(1))
        code = _act_code(act)
        if code:
            cand = f"{code}-{num.upper()}"
            if cand in allowed or corpus.exists(cand):
                return cand
    return c


def sections_named_in_text(text: str) -> list[str]:
    out = []
    for m in _SECTION_ACT.finditer(text):
        code = _act_code(m.group(2))
        if code:
            out.append(f"{code}-{m.group(1).upper()}")
    for m in _ACT_SECTION.finditer(text):
        code = _act_code(m.group(1))
        if code:
            out.append(f"{code}-{m.group(2).upper()}")
    return out


def check(answer, allowed_ids: set[str], corpus) -> tuple[object, dict]:
    allowed_base = {a.split("@")[0] for a in allowed_ids}

    def grounded(c: str) -> bool:
        return corpus.exists(c) and (c in allowed_ids or c.split("@")[0] in allowed_base)

    original = list(answer.citations)
    kept, dropped, renamed = [], [], []
    for c in original:
        n = normalise(c, allowed_ids | allowed_base, corpus)
        if n != c:
            renamed.append([c, n])
        if grounded(n):
            if n not in kept:
                kept.append(n)
        else:
            dropped.append(c)

    recovered = []
    if not answer.abstain:
        for sid in sections_named_in_text(answer.answer):
            if sid not in kept and grounded(sid):
                kept.append(sid)
                recovered.append(sid)

    ungrounded = [c for c in original if not grounded(c)]       # as the model wrote them
    action = "dropped" if dropped else ("repaired" if (recovered or renamed) else "none")
    flags = {
        "ungrounded": ungrounded,
        "n_ungrounded": len(ungrounded),
        "action": action,
        "policy": "normalise+drop+recover",
        "dropped": dropped,
        "renamed": renamed,
        "recovered": recovered,
        "citations_before": original,
        "citations_after": kept,
    }
    if kept == original:
        return answer, flags
    return Answer(answer.answer, kept, answer.abstain, answer.parse_ok), flags
