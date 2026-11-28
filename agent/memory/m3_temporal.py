"""M3: Temporal graph memory (group G19).

Every conversation gets its own small typed graph whose edges carry the turn they were
written in and, where the user gave one, a date:

    (matter)   --about--------> (topic: "pawnee's right of retainer")
    (matter)   --occurred_on--> (date 2025-03-03)
    (user)     --marked-------> (date 2009-12-31)            reference date for "before/after"
    (matter)   --concerns-----> (PPC-509)                     named by the user, or cited by the bot
    (PPC-509)  --amended_by---> (Act I of 2010, s. 2)  year=2010
    (matter)   --refers_to----> (case "Syed Kazim Raza v. The State, Cr.Appeal 184/2014")
    (matter)   --involves-----> (party "my neighbour")
    (fact t1)  --corrected_by-> (fact t2)                     old edge kept, marked superseded

Design rules (see MEMORY.md for the full write/read policy):
  * Only what the USER states is written as a fact. Retrieved documents, tool outputs and
    the bot's own prose are never written. The bot's citations are written only when the
    citation monitor found them grounded AND they match the user's matter.
  * The law layer (section titles and the dated `amended_by` notes) comes from the
    official corpus metadata (`Corpus().get(id).meta["amended_by"]`), never from search results.
  * Corrections ("sorry", "actually", "I meant", "not X but Y") supersede the earlier
    edge instead of deleting it, so the timeline stays auditable in traces.
  * Reads are ranked by priority and cut to the token budget; the lowest-value lines
    (generic facts, older amendment notes) are dropped first.

Two environment switches exist only for the Step 5 ablation (never set for the main runs):
  QA_M3_BUDGET=<tokens>   use a different memory budget than config.yaml
  QA_M3_NO_LAW=1          turn the law-version layer off (facts and dates only)
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable

from .base import Memory, MemoryRead

# ---------------------------------------------------------------- vocabularies
ACTS = {
    "PPC": "Pakistan Penal Code, 1860",
    "CPC": "Code of Civil Procedure, 1908",
    "CA": "Contract Act, 1872",
    "LA": "Limitation Act, 1908",
    "SRA": "Specific Relief Act, 1877",
    "TPA": "Transfer of Property Act, 1882",
    "AA": "Arms Act, 1878",
}
# Order matters: longer / more specific names first.
_ACT_PATTERNS = [
    ("CRPC", r"code of criminal procedure|cr\.?\s?p\.?\s?c\.?|criminal procedure code"),
    ("CPC", r"code of civil procedure|civil procedure code|\bc\.?p\.?c\.?(?![a-z])"),
    ("PPC", r"pakistan penal code|\bpenal code|\bp\.?p\.?c\.?(?![a-z])"),
    ("TPA", r"transfer of property act|\bt\.?p\.?a\.?(?![a-z])"),
    ("SRA", r"specific relief act|\bs\.?r\.?a\.?(?![a-z])"),
    ("LA", r"limitation act"),
    ("CA", r"(?<!indian )contract act"),
    ("AA", r"arms act"),
]
_ACT_RE = [(code, re.compile(p, re.I)) for code, p in _ACT_PATTERNS]
# Any other statute the user names ("Punjab Tenancy Act, 1887", "Copyright Ordinance, 1962").
_OTHER_LAW = re.compile(
    r"\b((?:[A-Z][\w'()-]*\s+){1,6}(?:Act|Ordinance|Order|Rules|Regulations|Constitution)(?:,?\s+\d{4})?)")

OTHER_NAMES = {"CRPC": "Code of Criminal Procedure, 1898"}
_NOT_A_LAW = {"which", "what", "the", "this", "that", "same", "amending", "inserting", "old", "new", "whole", "entire",
              "relevant", "above", "said", "an", "a", "another", "other", "parent", "principal", "act"}
# Words that appear in almost every judgment title; they do not link a judgment to the user's case.
_LEGAL_GENERIC = {"state", "province", "sindh", "government", "pakistan", "other", "another", "appeal", "criminal",
                  "petition", "court", "high", "karachi", "hyderabad", "sukkur", "larkana", "circuit", "bench",
                  "versu", "through", "secretary", "federation", "respondent", "petitioner", "applicant", "accused"}

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE_PATTERNS = [
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}\.?,?\s+(\d{{4}})\b", re.I), "dmy"),
    (re.compile(rf"\b{_MON}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I), "mdy"),
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), "iso"),
    (re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b"), "dmy_num"),   # Pakistani convention: day first
]
_SECTION = re.compile(
    r"\b(?:sections?|sec\.|s\.|u/s\.?)\s*(\d{1,4})(?:-?([A-Za-z]{1,2}))?\b(\s*\(\s*\w{1,4}\s*\))?", re.I)
_ACT_SECTION = re.compile(r"\b(PPC|CPC|TPA|SRA|CA|LA|AA)\s*(?:section|sec\.|s\.)?\s*(\d{1,4})(?:-?([A-Za-z]{1,2}))?\b")
_CASE_NO = re.compile(
    r"\b((?:Cr(?:iminal)?\.?\s*(?:Appeal|Acq(?:uittal)?\.?\s*A(?:ppeal)?\.?|Rev(?:ision)?\.?|Misc\.?|Bail\s+Application|B\.?A\.?|Jail\s+Appeal)"
    r"|Civil\s+(?:Appeal|Revision|Suit)|C\.?P\.?|Constitutional\s+Petition|Suit|J\.?M\.?|ITRA|H\.?C\.?A\.?|R\.?A\.?|Revision\s+Application)"
    r"\s*(?:No\.?\s*)?(?:[A-Z]-)?\s*\d{1,6}\s*(?:/|\s+of\s+)\s*\d{4})", re.I)
_PARTIES = re.compile(
    r"\b([A-Z][\w.'&-]*(?:\s+(?:[A-Z][\w.'&-]*|s/o|d/o|w/o|bin|binte|&))*)\s+(?:v\.|vs\.?|versus)\s+"
    r"((?:[Tt]he\s+)?[A-Z][\w.'&-]*(?:\s+(?:[A-Z][\w.'&-]*|&|and\s+another|and\s+others))*)")
_CORRECTION = re.compile(
    r"\b(sorry|actually|correction|i meant|i mean|let me correct|i was wrong|i made a mistake|"
    r"i misspoke|to clarify|i got (?:it|that|the \w+) wrong|wrong date|i mixed up|not .{1,40} but)\b", re.I)
_NEGATED_BEFORE = re.compile(r"(?:\bnot|\binstead of|\brather than|\bisn't|\bwasn't)\s+(?:on\s+|the\s+|in\s+)?$", re.I)
_REF_DATE_CUE = re.compile(
    r"\b(marked|timeline|my notes|in my notes|date i|i have written|reference date|as of|as on|compare|"
    r"on my calendar|checking the law on|law on that date|the date i gave)\b", re.I)
_CASE_DATE_CUE = re.compile(r"\b(decided|judgment|judgement|order dated|dated|hearing|the court|appeal|petition)\b", re.I)
_TOPIC = re.compile(
    r"\b(?:matter|case|issue|problem|dispute|question|situation|complaint)\s+"
    r"(?:about|regarding|concerning|relating to|related to|involving|over)\s+(.+?)(?:[.?!](?:\s|$)|$)", re.I)
_PARTY = re.compile(
    r"\b(?:my|the|our|his|her)\s+(neighbou?r|brother(?:-in-law)?|sister(?:-in-law)?|cousin|uncle|aunt|father|mother|"
    r"son|daughter|wife|husband|landlord|tenant|employer|employee|business partner|partner|supplier|customer|"
    r"friend|colleague|servant|driver|shopkeeper|buyer|seller|agent|bank|client|guard|tenant)\b", re.I)
_META = re.compile(
    r"\b(keep (?:your|the|it) (?:answer|reply)|short answer|brief|exact citation|please cite|cite the|citation for|"
    r"for my (?:file|notes|records|class)|moot court|class notes|case note|group discussion|in plain english|"
    r"abbreviation|not familiar|i want to understand|i need to turn|for (?:an|my) (?:assignment|exam|class|essay))\b", re.I)
_AMEND_Q = re.compile(r"\b(amend\w*|substitut\w*|insert\w*|omit\w*|repeal\w*|version|in force|changed?|"
                      r"chang\w+|added|before or after|which year|what year|when was)\b", re.I)
_REFERS_BACK = re.compile(r"\b(this|that|the same|the) (section|provision|law|act|case|judgment|order|matter)\b|"
                          r"\bwhat i told you|\bi mentioned|\bwe were discussing|\bmy matter|\bmy case|\bgiven what", re.I)
# Lay words -> the legal vocabulary the statutes use. Written as "concept" nodes next to the
# user's fact, so the fixed BM25 retriever can match a story told in everyday words.
_CONCEPTS = [
    (r"\b(owe|owed|owing|loan|lent|borrow\w*|debt\w*|repay\w*|instal+ments?)\b", "debt debtor creditor"),
    (r"\b(invoices?|bills?|dues)\b", "debts payment creditor"),
    (r"\b(paid|payment|pays?)\b", "payment"),
    (r"\b(left (?:it |them )?with me|gave me .{0,30}to keep|deposit\w*|entrust\w*|handed over|kept with)\b",
     "bailment bailee bailor goods"),
    (r"\b(repair\w*|cut|polish\w*|stitch\w*|tailor|mechanic|service charges?|fee|labour)\b", "bailee labour remuneration"),
    (r"\b(found|lost|finder)\b", "finder goods lost owner"),
    (r"\b(rent\w*|tenant|landlord|lease\w*)\b", "lease lessor lessee rent"),
    (r"\b(mortgag\w+)\b", "mortgage mortgagor mortgagee"),
    (r"\b(sold|sell\w*|buy\w*|bought|purchas\w+)\b", "sale buyer seller"),
    (r"\b(plot|land|house|flat|shop premises|property)\b", "immovable property"),
    (r"\b(promis\w+|agreement|agreed|deal|contract\w*)\b", "contract agreement promise"),
    (r"\b(cheques?|checks?)\b.{0,40}\b(bounc\w+|dishonou?r\w*|return\w*)", "cheque dishonestly issues dishonoured"),
    (r"\b(stole|stolen|steal\w*|took my|taken from|theft)\b", "theft movable property dishonestly"),
    (r"\b(snatch\w*|robb\w+|at gunpoint)\b", "robbery"),
    (r"\b(cheat\w*|fraud\w*|deceiv\w+|scam\w*)\b", "cheating dishonestly inducing delivery"),
    (r"\b(threat\w*|intimidat\w+)\b", "criminal intimidation"),
    (r"\b(hit|beat\w*|slapp\w+|injur\w+|hurt)\b", "hurt"),
    (r"\b(killed|murder\w*|death)\b", "qatl"),
    (r"\b(gun|pistol|rifle|weapon|firearm|licen[cs]e)\b", "arms licence"),
    (r"\b(trespass\w*|entered my|broke into)\b", "criminal trespass house"),
    (r"\b(defam\w+|insult\w*|reputation)\b", "defamation"),
    (r"\b(forg\w+|fake documents?|fabricat\w+)\b", "forgery"),
    (r"\b(bribe\w*|kickback)\b", "gratification public servant"),
    (r"\b(kidnap\w*|abduct\w*)\b", "kidnapping abduction"),
    (r"\b(late|delay\w*|time limit|years? ago|expired)\b", "limitation period"),
    (r"\b(stop (?:him|her|them)|injunction|restrain\w*)\b", "injunction"),
    (r"\b(guarantee\w*|surety)\b", "surety guarantee"),
    (r"\b(agent|on my behalf)\b", "agent principal"),
    (r"\b(gift\w*)\b", "gift"),
]
_CONCEPT_RE = [(re.compile(p, re.I), t) for p, t in _CONCEPTS]


def concepts_of(text: str) -> list[str]:
    out = []
    for rx, terms in _CONCEPT_RE:
        if rx.search(text):
            for t in terms.split():
                if t not in out:
                    out.append(t)
    return out


_DATE_FILLER = {"happened", "occurred", "took", "place", "date", "notes", "note", "written", "marked", "timeline",
                 "looking", "reading", "making", "preparing", "1860", "1872", "1877", "1878", "1882", "1908"}
_YEAR = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("""a an and are as at be been but by can could did do does for from had has have he her him his how i if
in into is it its me my no not of on or our she so that the their them then there they this to was we were what when
where which who why will with would you your yes also just about after before over under than very more most some any
all one two three such may might shall should must am get got go went said told tell know want need like please
other others same only still really because while""".split())


def _words(text: str) -> set[str]:
    out = set()
    for w in _WORD.findall(text.lower()):
        if w in _STOP or len(w) < 3:
            continue
        out.add(w[:-1] if w.endswith("s") and len(w) > 4 else w)   # crude plural folding
    return out


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.?!])\s+(?=[A-Z\"'(])", text.strip())
    return [p.strip() for p in parts if p.strip()]


_CORPUS = None


def _corpus():
    """The official law catalogue (titles and amendment notes). Loaded once, read-only."""
    global _CORPUS
    if _CORPUS is None:
        from harness.common import Corpus
        _CORPUS = Corpus()
    return _CORPUS


# ---------------------------------------------------------------- graph
@dataclass
class Edge:
    src: str
    rel: str
    dst: str
    turn: int
    attrs: dict = field(default_factory=dict)
    valid: bool = True
    superseded_turn: int | None = None


@dataclass
class SessionGraph:
    nodes: dict = field(default_factory=dict)     # node id -> attributes (always has "type")
    edges: list = field(default_factory=list)
    act_context: str | None = None                # last Act the user named (resolves "section 5" later)
    focus: str | None = None                      # the section currently under discussion

    def add_node(self, nid: str, **attrs) -> bool:
        new = nid not in self.nodes
        self.nodes.setdefault(nid, {}).update(attrs)
        return new

    def add_edge(self, src, rel, dst, turn, **attrs) -> Edge:
        for e in self.edges:                       # idempotent: same valid edge is not duplicated
            if e.valid and (e.src, e.rel, e.dst) == (src, rel, dst):
                return e
        e = Edge(src, rel, dst, turn, attrs)
        self.edges.append(e)
        return e

    def valid(self, rel: str | None = None, src: str | None = None) -> list[Edge]:
        return [e for e in self.edges if e.valid and (rel is None or e.rel == rel) and (src is None or e.src == src)]

    def supersede(self, rel: str, turn: int, keep: str | None = None) -> list[Edge]:
        out = []
        for e in self.valid(rel):
            if e.dst != keep:
                e.valid, e.superseded_turn = False, turn
                out.append(e)
        return out


# ---------------------------------------------------------------- extraction
def parse_dates(text: str) -> list[tuple[str, int, int]]:
    """All calendar dates in text as (YYYY-MM-DD, start, end)."""
    found = []
    for rx, kind in _DATE_PATTERNS:
        for m in rx.finditer(text):
            try:
                if kind == "dmy":
                    d, mo, y = int(m.group(1)), _MONTHS[m.group(2).lower()[:3]], int(m.group(3))
                elif kind == "mdy":
                    mo, d, y = _MONTHS[m.group(1).lower()[:3]], int(m.group(2)), int(m.group(3))
                elif kind == "iso":
                    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                else:
                    d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            except (KeyError, ValueError):
                continue
            if 1 <= mo <= 12 and 1 <= d <= 31 and 1800 <= y <= 2100:
                if not any(s <= m.start() < e for _, s, e in found):
                    found.append((f"{y:04d}-{mo:02d}-{d:02d}", m.start(), m.end()))
    return sorted(found, key=lambda x: x[1])


def find_acts(text: str) -> list[tuple[str, int]]:
    """Acts named in text as (code, position). Codes outside the corpus (CRPC, OTHER:...) included."""
    out = []
    for code, rx in _ACT_RE:
        for m in rx.finditer(text):
            if not any(abs(p - m.start()) < 3 for _, p in out):
                out.append((code, m.start()))
    known = "|".join(p for _, p in _ACT_PATTERNS)
    for m in _OTHER_LAW.finditer(text):
        name = re.sub(r"^(?:The|This|That|Which|What|Under|Our|Any|Each|Every|In|Of|By|And|Or)\s+", "", m.group(1).strip())
        words = name.split()
        has_year = bool(re.search(r"\d{4}$", name))
        if re.search(known, name, re.I) or (len(words) < 2 or (len(words) == 2 and not has_year
                                                                and words[0].lower() in _NOT_A_LAW)):
            continue
        if words[0].lower() in _NOT_A_LAW:
            continue
        if any(abs(p - m.start()) < len(name) for _, p in out):
            continue
        out.append((f"OTHER:{name}", m.start()))
    return sorted(out, key=lambda x: x[1])


def find_sections(text: str, act_context: str | None) -> list[dict]:
    """Section mentions with their Act resolved from the same sentence, else the conversation."""
    out = []
    for sent in _sentences(text) or [text]:
        acts = find_acts(sent)
        spans = []
        for m in _SECTION.finditer(sent):
            spans.append((m.group(1) + (m.group(2) or "").upper(), m.start(), m.end(), None))
        for m in _ACT_SECTION.finditer(sent):
            spans.append((m.group(2) + (m.group(3) or "").upper(), m.start(), m.end(), m.group(1)))
        for num, s, e, explicit in spans:
            act = explicit
            if act is None and acts:
                after = [a for a, p in acts if p >= e and p - e < 80]
                before = [a for a, p in acts if p < s]
                act = after[0] if after else (before[-1] if before else acts[0][0])
            act = act or act_context
            negated = bool(_NEGATED_BEFORE.search(sent[max(0, s - 20):s]))
            out.append({"num": num, "act": act, "negated": negated, "sentence": sent})
    seen, uniq = set(), []
    for x in out:
        k = (x["num"], x["act"])
        if k not in seen:
            seen.add(k)
            uniq.append(x)
    return uniq


def section_id(num: str, act: str | None) -> str | None:
    """Corpus id for a section, or None if the Act is unknown. May not exist in the corpus."""
    if act and act in ACTS:
        return f"{act}-{num}"
    return None


def amendment_timeline(doc) -> list[dict]:
    """The official amendment notes of a section, each with the latest year it mentions."""
    rows = []
    for i, note in enumerate(doc.meta.get("amended_by") or []):
        years = [int(y) for y in _YEAR.findall(note)]
        rows.append({"note": " ".join(note.split()), "year": max(years) if years else None, "order": i})
    return rows


def find_cases(text: str) -> list[str]:
    refs = []
    for m in _PARTIES.finditer(text):
        refs.append(f"{m.group(1).strip()} v. {m.group(2).strip()}")
    for m in _CASE_NO.finditer(text):
        refs.append(" ".join(m.group(1).split()))
    return refs


# ---------------------------------------------------------------- memory
class TemporalGraphMemory(Memory):
    code = "M3"
    backend = None
    seed = 13

    def __init__(self):
        self.graphs: dict[str, SessionGraph] = {}
        self.budget_override = int(os.environ["QA_M3_BUDGET"]) if os.environ.get("QA_M3_BUDGET") else None
        self.law_layer = os.environ.get("QA_M3_NO_LAW", "") not in ("1", "true", "yes")

    def reset(self, session_id):
        self.graphs[session_id] = SessionGraph()

    def _g(self, session_id) -> SessionGraph:
        if self.graphs.get(session_id) is None:
            self.graphs[session_id] = SessionGraph()
        return self.graphs[session_id]

    # ------------------------------------------------------------ write
    def write(self, session_id, turn, user_msg, answer, state):
        g = self._g(session_id)
        written: list[dict] = []
        correcting = bool(_CORRECTION.search(user_msg))
        g.add_node("matter", type="matter")

        # 1. Acts named: remember the latest one for resolving bare "section N" later.
        for act, _ in find_acts(user_msg):
            if act in ACTS:
                g.act_context = act
            elif g.add_node(f"law:{act}", type="other_law", name=OTHER_NAMES.get(act, act.split(":", 1)[-1]), turn=turn):
                written.append({"op": "node", "type": "other_law", "id": act, "turn": turn})

        # 2. Sections named by the user (negated ones are corrections: "not section 406").
        named = []
        for sec in find_sections(user_msg, g.act_context):
            sid = section_id(sec["num"], sec["act"])
            if sid is None:
                continue
            if sec["negated"]:
                for e in g.valid("concerns"):
                    if e.dst == sid:
                        e.valid, e.superseded_turn = False, turn
                        written.append({"op": "supersede", "rel": "concerns", "id": sid, "turn": turn})
                continue
            named.append(sid)
        if named:
            if correcting:   # "sorry, I meant section 420": the user's earlier pick is replaced
                for e in g.valid("concerns"):
                    if e.attrs.get("source") == "user" and e.dst not in named:
                        e.valid, e.superseded_turn = False, turn
                        written.append({"op": "supersede", "rel": "concerns", "id": e.dst, "turn": turn})
            for sid in named:
                exists = _corpus().get(sid) is not None
                g.add_node(sid, type="section" if exists else "missing_section", turn=turn)
                g.add_edge("matter", "concerns", sid, turn, source="user", exists=exists)
                written.append({"op": "edge", "rel": "concerns", "id": sid, "source": "user", "exists": exists, "turn": turn})
            g.focus = named[-1]

        # 3. Dates, typed by the words around them; a correction replaces the earlier date of the same role.
        for iso, s, e in parse_dates(user_msg):
            window = user_msg[max(0, s - 90): e + 40]
            if _NEGATED_BEFORE.search(user_msg[max(0, s - 20):s]):
                for ed in g.valid():
                    if ed.dst == f"date:{iso}":
                        ed.valid, ed.superseded_turn = False, turn
                        written.append({"op": "supersede", "rel": ed.rel, "date": iso, "turn": turn})
                continue
            if _REF_DATE_CUE.search(window):
                rel = "marked"
            elif find_cases(user_msg) and _CASE_DATE_CUE.search(window):
                rel = "case_dated"
            else:
                rel = "occurred_on"
            if correcting:
                for old in g.supersede(rel, turn, keep=f"date:{iso}"):
                    written.append({"op": "supersede", "rel": rel, "date": old.dst[5:], "turn": turn})
            g.add_node(f"date:{iso}", type="date", iso=iso)
            g.add_edge("matter", rel, f"date:{iso}", turn)
            written.append({"op": "edge", "rel": rel, "date": iso, "turn": turn})

        # 4. Cases the user refers to (party names and case numbers).
        for ref in find_cases(user_msg):
            cid = f"case:{ref.lower()}"
            if g.add_node(cid, type="case", ref=ref, turn=turn):
                g.add_edge("matter", "refers_to", cid, turn)
                written.append({"op": "edge", "rel": "refers_to", "case": ref, "turn": turn})

        # 5. The matter topic ("a matter about X") and plain facts, sentence by sentence.
        for sent in _sentences(user_msg):
            m = _TOPIC.search(sent)
            if m and len(m.group(1)) > 3:
                topic = m.group(1).strip().rstrip(".")
                topic = re.sub(r"\.\s*It happened.*$", "", topic, flags=re.I)
                if correcting:
                    g.supersede("about", turn)
                tid = f"topic:{topic.lower()}"
                g.add_node(tid, type="topic", text=topic)
                g.add_edge("matter", "about", tid, turn)
                written.append({"op": "edge", "rel": "about", "topic": topic, "turn": turn})
                continue
            kind = self._classify(sent)
            if kind != "fact":
                continue
            fid = f"fact:t{turn}:{len(g.nodes)}"
            new_words = _words(sent)
            replaced = None
            if correcting:
                best, best_sim = None, 0.0
                for e in g.valid("states"):
                    old = _words(g.nodes[e.dst]["text"])
                    sim = len(old & new_words) / max(1, len(old | new_words))
                    if sim > best_sim:
                        best, best_sim = e, sim
                if best is not None and best_sim >= 0.2:
                    best.valid, best.superseded_turn = False, turn
                    replaced = best
                    written.append({"op": "supersede", "rel": "states", "turn_of_old": best.turn,
                                    "old": g.nodes[best.dst]["text"][:120], "turn": turn})
            g.add_node(fid, type="fact", text=sent, turn=turn,
                       corrects=replaced.turn if replaced else None)
            g.add_edge("matter", "states", fid, turn)
            if replaced is not None:
                g.add_edge(replaced.dst, "corrected_by", fid, turn)
            written.append({"op": "edge", "rel": "states", "fact": sent[:160], "turn": turn,
                            "corrects_turn": replaced.turn if replaced else None})
            for pm in _PARTY.finditer(sent):
                pid = f"party:{pm.group(1).lower()}"
                g.add_node(pid, type="party", text=pm.group(1).lower())
                g.add_edge("matter", "involves", pid, turn)
            for term in concepts_of(sent):
                g.add_node(f"concept:{term}", type="concept", text=term)
                g.add_edge("matter", "has_concept", f"concept:{term}", turn)
            if replaced is not None:      # concepts that only the corrected sentence carried are retired
                still = set(concepts_of(" ".join(g.nodes[e.dst]["text"] for e in g.valid("states"))))
                for e in g.valid("has_concept"):
                    if g.nodes[e.dst]["text"] not in still:
                        e.valid, e.superseded_turn = False, turn

        # 6. The bot's citations: only grounded ones that fit the user's matter (never its prose).
        written += self._write_bot_citations(g, turn, answer, state)
        return written

    @staticmethod
    def _classify(sent: str) -> str:
        if sent.rstrip().endswith("?"):
            return "question"
        if _META.search(sent):
            return "meta"
        # what is left once dates and law references are removed (they are stored as their own nodes)
        rest = sent
        for _, s, e in reversed(parse_dates(rest)):
            rest = rest[:s] + rest[e:]
        rest = _SECTION.sub(" ", rest)
        for _, rx in _ACT_RE:
            rest = rx.sub(" ", rest)
        words = _words(rest) - _DATE_FILLER
        if re.match(r"^(sorry|ok|okay|thanks|thank you)\b", sent, re.I) and len(words) <= 4:
            return "meta"
        return "fact" if len(words) >= 2 else "meta"

    def _write_bot_citations(self, g: SessionGraph, turn: int, answer, state: dict) -> list[dict]:
        if answer is None or getattr(answer, "abstain", False):
            return []
        flags = (state or {}).get("cite_flags") or {}
        bad = set(flags.get("ungrounded") or []) | set(flags.get("dropped") or [])
        context = set()
        for nid, attrs in g.nodes.items():
            if attrs.get("type") in ("topic", "fact", "case"):
                context |= _words(attrs.get("text") or attrs.get("ref") or "")
        out = []
        for cid in list(getattr(answer, "citations", []) or [])[:4]:
            base = cid.split("@")[0]
            doc = _corpus().get(base)
            if base in bad or doc is None:
                continue
            if g.focus == base or any(e.dst == base for e in g.valid("concerns")):
                continue                                   # already known from the user
            title_words = _words(doc.title + " " + (doc.meta.get("case_no") or ""))
            if doc.kind == "judgment":
                title_words -= _LEGAL_GENERIC
            overlap = len(title_words & (context - _LEGAL_GENERIC if doc.kind == "judgment" else context))
            need = 1 if doc.kind == "judgment" else max(1, min(2, len(title_words) // 3))
            if overlap < need:
                continue                                   # unrelated to what the user told us: not kept
            g.add_node(base, type="judgment" if doc.kind == "judgment" else "section", turn=turn)
            g.add_edge("matter", "concerns", base, turn, source="assistant", exists=True)
            out.append({"op": "edge", "rel": "concerns", "id": base, "source": "assistant(grounded)", "turn": turn})
        return out

    # ------------------------------------------------------------ read
    def read(self, session_id, query, budget_tokens, count_tokens: Callable[[str], int]) -> MemoryRead:
        g = self._g(session_id)
        budget = self.budget_override or budget_tokens
        corpus = _corpus()
        asks_amend = bool(_AMEND_Q.search(query))
        refers_back = bool(_REFERS_BACK.search(query))

        # Law mentioned in THIS message (not yet written): resolved against the conversation's Act.
        q_sections = [s for s in find_sections(query, g.act_context) if not s["negated"]]
        q_ids = [section_id(s["num"], s["act"]) for s in q_sections]
        q_ids = [x for x in q_ids if x]
        q_other = [a for a, _ in find_acts(query) if a not in ACTS]
        q_cases = find_cases(query)

        blocks: list[tuple[int, str, dict, list[str]]] = []   # (priority, line, trace item, doc ids)

        def add(prio, line, item, ids=()):
            blocks.append((prio, line, item, list(ids)))

        # --- law layer ------------------------------------------------------
        if self.law_layer:
            for a in q_other:
                add(0, f"- {OTHER_NAMES.get(a, a.split(':', 1)[-1])}: this law is NOT in the document collection.",
                    {"kind": "missing_law", "law": a})
            for nid, attrs in g.nodes.items():
                if attrs.get("type") == "other_law" and not any(nid == f"law:{a}" for a in q_other):
                    add(5, f"- {attrs['name']} (named turn {attrs['turn']}): NOT in the document collection.",
                        {"kind": "missing_law", "law": attrs["name"]})
            ref_dates = [g.nodes[e.dst]["iso"] for e in g.valid("marked")]
            event_dates = [g.nodes[e.dst]["iso"] for e in g.valid("occurred_on")]
            compare_dates = (ref_dates or event_dates)[-2:]

            law_ids = []      # (id, origin, turn)
            for sid in q_ids:
                law_ids.append((sid, "named in this message", None))
            if g.focus and g.focus not in q_ids:
                law_ids.append((g.focus, "named by the user", self._turn_of(g, g.focus)))
            for e in g.valid("concerns"):
                if e.dst not in [x[0] for x in law_ids]:
                    origin = "named by the user" if e.attrs.get("source") == "user" else "identified earlier (verified citation)"
                    law_ids.append((e.dst, origin, e.turn))

            for rank, (sid, origin, t) in enumerate(law_ids):
                doc = corpus.get(sid)
                is_focus = sid == g.focus or sid in q_ids
                when = f", turn {t}" if t else ""
                if doc is None:
                    add(0, f"- {sid}: no such section exists in the documents ({origin}{when}).",
                        {"kind": "missing_section", "id": sid})
                    continue
                if doc.kind == "judgment":
                    add(3, f"- [{sid}] {doc.title[:110]} ({doc.meta.get('date', '')}; {origin}{when})",
                        {"kind": "case", "id": sid}, [sid])
                    continue
                act = ACTS.get(doc.meta.get("act_short"), doc.meta.get("act", ""))
                focus_tag = " <- section under discussion" if sid == g.focus and len(law_ids) > 1 else ""
                add(1 if is_focus else 3,
                    f"- [{sid}] {act}, section {doc.meta.get('section')}: {doc.title[:90]} ({origin}{when}){focus_tag}",
                    {"kind": "section", "id": sid, "origin": origin}, [sid])
                show_amend = (asks_amend or bool(compare_dates)) and (is_focus or (refers_back and rank == 0))
                if not show_amend:
                    continue
                tl = amendment_timeline(doc)
                if not tl:
                    add(1, f"  amendment notes for [{sid}]: none in the documents (no recorded amendment).",
                        {"kind": "amendments", "id": sid, "n": 0}, [sid])
                    continue
                dated = [r for r in tl if r["year"]]
                latest = max(dated, key=lambda r: (r["year"], r["order"])) if dated else tl[-1]
                ordered = sorted(tl, key=lambda r: (r["year"] or 0, r["order"]))
                add(1, f"  most recent amendment of [{sid}]: year {latest['year'] or 'not stated'} - "
                       f"\"{latest['note'][:220]}\"", {"kind": "amendment_latest", "id": sid, "year": latest["year"]}, [sid])
                for r in ordered[::-1]:
                    if r is latest:
                        continue
                    add(4, f"  earlier note ({r['year'] or 'year not stated'}): \"{r['note'][:140]}\"",
                        {"kind": "amendment", "id": sid, "year": r["year"]}, [sid])
                for d in compare_dates:
                    if latest["year"]:
                        y = int(d[:4])
                        rel = "BEFORE" if latest["year"] < y else "AFTER" if latest["year"] > y else "in the SAME YEAR as"
                        add(1, f"  timeline: the {latest['year']} change is {rel} the user's date {d}.",
                            {"kind": "timeline", "id": sid, "date": d, "relation": rel}, [sid])

        # --- user facts -----------------------------------------------------
        for e in g.valid("about"):
            add(1, f"- matter (turn {e.turn}): {g.nodes[e.dst]['text']}", {"kind": "topic", "turn": e.turn})
        for e in g.valid("occurred_on"):
            add(1, f"- events happened on {g.nodes[e.dst]['iso']} (turn {e.turn})", {"kind": "date", "rel": "occurred_on"})
        for e in g.valid("marked"):
            add(1, f"- date the user marked for comparison: {g.nodes[e.dst]['iso']} (turn {e.turn})",
                {"kind": "date", "rel": "marked"})
        for e in g.valid("case_dated"):
            add(2, f"- date of the court order the user mentioned: {g.nodes[e.dst]['iso']} (turn {e.turn})",
                {"kind": "date", "rel": "case_dated"})
        for e in g.valid("refers_to"):
            add(2, f"- case the user mentioned (turn {e.turn}): {g.nodes[e.dst]['ref']}", {"kind": "case_ref"})
        facts = g.valid("states")
        for i, e in enumerate(facts):
            n = g.nodes[e.dst]
            tag = f"turn {e.turn}, corrects turn {n['corrects']}" if n.get("corrects") else f"turn {e.turn}"
            prio = 1 if n.get("corrects") else (2 if i < 6 else 4)
            add(prio, f"- ({tag}) {n['text']}", {"kind": "fact", "turn": e.turn, "corrects": n.get("corrects")})
        concepts = [g.nodes[e.dst]["text"] for e in g.valid("has_concept")]
        if concepts and not g.valid("about"):
            add(3, f"- legal terms for these facts: {', '.join(concepts[:12])}", {"kind": "concepts", "terms": concepts[:12]})
        superseded = [e for e in g.edges if not e.valid and e.rel != "has_concept"]
        if superseded:
            add(4, f"- note: {len(superseded)} earlier statement(s) were corrected by the user; only the corrected "
                   f"versions are listed.", {"kind": "superseded", "n": len(superseded)})

        # --- fit to budget: highest priority first, then print in a stable order ---------
        kept, used = [], 0
        for idx, (prio, line, item, ids) in sorted(enumerate(blocks), key=lambda x: (x[1][0], x[0])):
            t = count_tokens(line) + 1
            if used + t > budget - 12:
                continue
            kept.append(idx)
            used += t
        kept.sort()
        law_lines = [blocks[i] for i in kept if blocks[i][2]["kind"] in
                     ("missing_law", "missing_section", "section", "case", "amendments", "amendment_latest",
                      "amendment", "timeline")]
        fact_lines = [blocks[i] for i in kept if blocks[i] not in law_lines]
        parts = []
        if fact_lines:
            parts.append("What the user told us (latest corrections win):")
            parts += [b[1] for b in fact_lines]
        if law_lines:
            parts.append("Law timeline (from the official amendment notes):")
            parts += [b[1] for b in law_lines]
        text = "\n".join(parts)
        ids = []
        for b in law_lines:
            for x in b[3]:
                if x not in ids:
                    ids.append(x)
        items = [blocks[i][2] for i in kept]
        return MemoryRead(text=text, doc_ids=ids, items=items,
                          retrieval_hint=self._hint(g, query, q_ids, q_cases))

    @staticmethod
    def _turn_of(g: SessionGraph, sid: str) -> int | None:
        for e in g.valid("concerns"):
            if e.dst == sid:
                return e.turn
        return None

    def _hint(self, g: SessionGraph, query: str, q_ids: list[str], q_cases: list[str]) -> str:
        """Words added to the BM25 query. Only things from EARLIER turns (the query already has its own)."""
        parts = []
        if not q_ids and g.focus and g.focus in [e.dst for e in g.valid("concerns")]:
            act, num = g.focus.split("-", 1)
            if act in ACTS:
                parts.append(f"section {num} {ACTS[act].split(',')[0]}")
        if not q_ids and not q_cases:
            topics = [g.nodes[e.dst]["text"] for e in g.valid("about")]
            if topics:
                parts.append(topics[-1])
            refs = [g.nodes[e.dst]["ref"] for e in g.valid("refers_to")]
            if refs and _REFERS_BACK.search(query) or (refs and not topics and not g.focus):
                parts.extend(refs[-2:])
            if not topics and not g.focus:
                # free-form story: legal terms for the facts, then words of the corrected and the opening facts
                # (the story is usually set up first; later turns are often small talk)
                parts.extend(g.nodes[e.dst]["text"] for e in g.valid("has_concept"))
                facts = g.valid("states")
                ranked = sorted(facts, key=lambda e: (0 if g.nodes[e.dst].get("corrects") else 1, e.turn))
                words: list[str] = []
                for e in ranked:
                    for w in sorted(_words(g.nodes[e.dst]["text"])):
                        if w not in words:
                            words.append(w)
                parts.append(" ".join(words[:10]))
            for e in g.valid("concerns"):
                if e.attrs.get("source") == "assistant" and e.dst != g.focus:
                    doc = _corpus().get(e.dst)
                    if doc is not None and doc.kind == "statute":
                        parts.append(f"section {doc.meta.get('section')} {doc.title[:60]}")
                        break
        return " ".join(p for p in parts if p).strip()

    # ------------------------------------------------------------ introspection (tests, MEMORY.md)
    def dump(self, session_id) -> dict:
        g = self._g(session_id)
        return {"focus": g.focus, "act_context": g.act_context,
                "edges": [{"src": e.src, "rel": e.rel, "dst": e.dst, "turn": e.turn, "valid": e.valid,
                           "superseded_turn": e.superseded_turn, **e.attrs} for e in g.edges]}
