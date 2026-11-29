"""Propose E1-E8 labels for failed turns (Step 4, item 5). A human confirms every row.

    python scripts/label_errors.py --group G19 --split dev --n 60 --out ERRORS_candidates.csv

For every scored turn that lost points (wrong, wrong citation, wrong refusal, bad JSON) it
reads the results row, the gold record, the prediction and the turn's trace, and proposes
ONE primary code (and a secondary one when two apply) with the evidence in `note`:

  E8  parse_ok = 0                                  (answer not in the JSON format)
  E6  should refuse, did not                        E7  refused although the gold answers it
  E3  memory-dependent turn and the earlier fact never reached the prompt (not in memory/hint)
  E4  memory-dependent turn, memory held the fact but a superseded/wrong one was used
  E1  the gold document was not retrieved and not in memory
  E2  T4: gold doc seen, but the answer gives another (older) amendment year
  E5  cites a document that does not support the answer (wrong / ungrounded citation)

The sample is spread over the four versions and the question types, so the 60 labels
describe every version. Copy the confirmed rows into ERRORS.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.common import load_config, read_jsonl  # noqa: E402
from harness.metrics import keywords_hit  # noqa: E402

_RET = {}


def _retriever():
    if "r" not in _RET:
        from harness.retriever import BM25Retriever
        _RET["r"] = BM25Retriever()
    return _RET["r"]

SPLIT_FILES = {"dev": "dev.jsonl", "smoke": "smoke.jsonl", "example": "example_sessions.jsonl"}
_YEAR = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
_GENERIC = set("need help with matter about happened that this have from what your there their which would could "
               "section code pakistan penal preparing case note".split())


def load_traces(group: str, split: str) -> dict:
    """(config, seed, session, turn) -> {span name: attributes} from the latest trace of each run."""
    out = {}
    tdir = ROOT / load_config()["paths"]["traces_dir"]
    for fp in sorted(tdir.glob(f"{group}_*_{split}_s*.jsonl")):
        spans = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        by_trace = defaultdict(dict)
        for s in spans:
            by_trace[s["trace_id"]][s["name"]] = s["attributes"]
        for t in by_trace.values():
            r = t.get("turn")
            if r:
                out[(r["config"], int(r["seed"]), r["session_id"], int(r["turn"]))] = t
    return out


def propose(row: dict, gold: dict, pred: dict, trace: dict, sess: dict) -> tuple[str, str, str]:
    ans = pred.get("answer", {}) if pred else {}
    text = ans.get("answer", "")
    cites = ans.get("citations", [])
    gold_c = [g.split("@")[0] for g in gold.get("citations", [])]
    seen = set((pred or {}).get("allowed_ids", []))
    retrieved = set((pred or {}).get("retrieved", []))
    mem = (trace.get("memory_read") or {}).get("text", "")
    codes, notes = [], []
    if row["parse_ok"] == "0":
        codes.append("E8"); notes.append("reply was not valid JSON")
    if row["abstain_expected"] == "1" and row["abstained"] == "0":
        codes.append("E6"); notes.append(f"answered ({', '.join(cites) or 'no cites'}) where the documents cannot answer")
    if row["abstain_expected"] == "0" and row["abstained"] == "1":
        codes.append("E7"); notes.append("said 'not sure' although " + ("the gold doc was in the prompt" if
                                                                       set(gold_c) & seen else "gold exists"))
    gold_seen = all(g in seen or g in {s.split("@")[0] for s in seen} for g in gold_c)
    if gold_c and not gold_seen and row["abstain_expected"] == "0":
        if gold.get("memory_dependent"):
            earlier = " ".join(sess["turns"][t - 1]["user"] for t in gold.get("depends_on_turns", []) if t >= 1)
            later = " ".join(t["user"] for t in sess["turns"] if t["user"] not in earlier).lower()
            key = [w for w in set(re.findall(r"[a-z0-9]{4,}", earlier.lower()))
                   if w not in later and w not in _GENERIC]          # words only the earlier turn had
            kept = sum(1 for w in key if w in mem.lower()) / max(1, len(key))
            if not mem or kept < 0.5:
                codes.append("E3"); notes.append(f"fact from turn(s) {gold.get('depends_on_turns')} not in the prompt;"
                                                 f" gold {gold_c} not retrieved")
            else:
                codes.append("E1"); notes.append(f"memory kept the fact but retrieval missed {gold_c}")
        else:
            codes.append("E1"); notes.append(f"{gold_c} not retrieved (got {sorted(retrieved)[:5]})")
    if sess.get("type") == "T4" and gold_seen and row["correct"] == "0" and row["abstained"] == "0":
        want = [k for k in gold.get("answer_keywords", []) if _YEAR.fullmatch(k)]
        got = _YEAR.findall(text)
        if want and got and want[0] not in got:
            codes.append("E2"); notes.append(f"gave year {got[-1]} instead of the most recent {want[0]}")
    if gold.get("memory_dependent") and gold_seen and row["correct"] == "0" and "corrects turn" in mem:
        codes.append("E4"); notes.append("answer used a statement the user had corrected")
    cp = row.get("cite_precision")
    if (row["ungrounded_cites"] not in ("", "0")) or (cp not in ("", None) and float(cp) < 1 and cites):
        wrong = [c for c in cites if c.split("@")[0] not in gold_c]
        if wrong:
            codes.append("E5"); notes.append(f"cited {wrong} which does not support the answer")
    if not codes and row["correct"] == "0":
        if not gold_seen:
            codes.append("E1"); notes.append("gold doc not in the prompt")
        else:
            # The right document was cited, but long judgments are split into chunks: re-run the fixed
            # retriever with the query recorded in the trace and check whether the answer was in what it saw.
            query = (trace.get("retrieve") or {}).get("query", "")
            seen_text = " ".join(h.text for h in _retriever().search(query) if h.doc_id in gold_c) if query else ""
            kws = gold.get("answer_keywords", [])
            if query and not keywords_hit(seen_text, kws):
                codes.append("E1"); notes.append(f"right document, but the retrieved chunks lack the answer {kws}")
            else:
                codes.append("E5"); notes.append(f"the cited document contains the answer {kws}; the answer contradicts it")
    # primary code = the root cause: unreadable format, then a lost / wrong memory fact, then retrieval,
    # then amendment, then the refusal decision, then the citation itself
    order = ["E8", "E3", "E4", "E1", "E2", "E6", "E7", "E5"]
    seen_codes = sorted(set(codes), key=order.index)
    if not seen_codes:      # flagged by a metric but no real mistake (e.g. a correct answer citing gold twice)
        return None, "", ""
    return seen_codes[0], (seen_codes[1] if len(seen_codes) > 1 else ""), "; ".join(notes)[:300]


def main(argv=None):
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", default="G19")
    p.add_argument("--split", default="dev")
    p.add_argument("--questions", default=None, help="question file for --split test")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--out", default="ERRORS_candidates.csv")
    a = p.parse_args(argv)
    qfile = a.questions or ROOT / cfg["paths"]["data_dir"] / SPLIT_FILES[a.split]
    sessions = {s["session_id"]: s for s in read_jsonl(qfile)}
    traces = load_traces(a.group, a.split)
    res = ROOT / cfg["paths"]["results_dir"]
    cands = defaultdict(list)
    for fp in sorted(res.glob(f"{a.group}_*_{a.split}_s*.csv")):
        preds = {(p["session_id"], int(p["turn"])): p for p in read_jsonl(fp.with_suffix(".pred.jsonl"))}
        with open(fp, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                failed = (row["correct"] == "0" or row["parse_ok"] == "0" or row["ungrounded_cites"] not in ("", "0")
                          or (row["cite_precision"] not in ("",) and float(row["cite_precision"]) < 1))
                if not failed:
                    continue
                sess = sessions[row["session_id"]]
                turn = int(row["turn"])
                gold = sess["turns"][turn - 1]["gold"]
                tr = traces.get((row["config"], int(row["seed"]), row["session_id"], turn), {})
                code, sec, note = propose(row, gold, preds.get((row["session_id"], turn)), tr, sess)
                if code is None:
                    continue
                cands[row["config"]].append({"config": row["config"], "seed": row["seed"], "session_id": row["session_id"],
                                             "turn": turn, "code": code, "secondary_code": sec, "note": note,
                                             "family": row["family"]})
    if not cands:
        sys.exit("no failed turns found (run the evaluations first)")
    rng = random.Random(13)
    per = max(1, a.n // len(cands))
    picked = []
    for c, rows in sorted(cands.items()):
        by_code = defaultdict(list)
        for r in rows:
            by_code[(r["code"], r["family"])].append(r)
        buckets = [rng.sample(v, len(v)) for _, v in sorted(by_code.items())]
        take = []
        while len(take) < per and any(buckets):           # round-robin over (code, type) for variety
            for b in buckets:
                if b and len(take) < per:
                    take.append(b.pop())
        picked += take
    rest = [r for rows in cands.values() for r in rows if r not in picked]
    rng.shuffle(rest)
    picked += rest[: max(0, a.n - len(picked))]
    picked.sort(key=lambda r: (r["config"], int(r["seed"]), r["session_id"], r["turn"]))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["config", "seed", "session_id", "turn", "code", "secondary_code", "note"])
        w.writeheader()
        w.writerows({k: r[k] for k in w.fieldnames} for r in picked[: a.n])
    total = sum(len(v) for v in cands.values())
    print(f"{total} failed turns found; wrote {min(a.n, len(picked))} proposed labels to {a.out}. "
          f"Check every row against its trace before copying it into ERRORS.csv.")


if __name__ == "__main__":
    main()
