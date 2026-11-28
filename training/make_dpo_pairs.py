"""Build DPO preference pairs for A2 (group G19) from the harness DPO seeds.

    python -m harness.build_sft_data --out data_sft.jsonl          # writes data_sft.dpo_seed.jsonl
    python -m training.make_dpo_pairs --seeds data_sft.dpo_seed.jsonl --out data_dpo.jsonl
    python -m harness.leakage_check data_dpo.jsonl

`chosen` is always the gold reply from the training split. `rejected` is a HARD negative
built for the question type, each aimed at one error code of the assignment:

  near_miss_doc  (E5)  cite a different document that IS in the prompt's DOCUMENTS
                       (same Act when possible) and put its number in the answer text
  adjacent_sec   (E5)  cite a neighbouring section of the same Act that was NOT retrieved
  false_refusal  (E7)  say "I am not sure" although the documents answer it
  wrong_outcome  (E5)  T2: right case, opposite outcome ("allowed" instead of "dismissed")
  old_amendment  (E2)  T4: an older amendment note / year instead of the most recent one
  hallucinate    (E6)  T5: answer confidently from the top retrieved document instead of refusing
  bad_format     (E8)  the same content as prose instead of the required JSON object

The random generator is seeded with the first fixed seed, so the file is reproducible.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

from harness.common import Corpus, load_config, read_jsonl, write_jsonl

_DOC_LINE = re.compile(r"^\[([^\]\s#]+)(?:#\d+)?\]", re.M)
_YEAR = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
_OUTCOME_SWAP = [
    (r"dismissed in limine", "allowed"), (r"dismissed", "allowed"), (r"allowed", "dismissed"),
    (r"set aside", "upheld"), (r"upheld", "set aside"), (r"disposed of", "dismissed"),
    (r"acquitted", "convicted"), (r"convicted", "acquitted"), (r"granted", "refused"), (r"refused", "granted"),
    (r"remanded", "dismissed"), (r"withdrawn", "allowed"), (r"partly allowed", "dismissed"),
]


def prompt_doc_ids(prompt: list[dict]) -> list[str]:
    user = next((m["content"] for m in prompt if m["role"] == "user"), "")
    docs = user.split("DOCUMENTS:", 1)[-1].split("\n\nMEMORY:", 1)[0]
    out = []
    for d in _DOC_LINE.findall(docs):
        if d not in out:
            out.append(d)
    return out


def reply(answer: str, citations: list[str], abstain: bool) -> list[dict]:
    return [{"role": "assistant", "content": json.dumps(
        {"answer": answer, "citations": citations, "abstain": abstain}, ensure_ascii=False)}]


def section_label(doc) -> str:
    return f"Section {doc.meta.get('section')} of the {doc.meta.get('act')}"


def swap_section(text: str, gold_doc, wrong_doc) -> str:
    """Replace the gold section number in the answer with the wrong one."""
    g, w = str(gold_doc.meta.get("section")), str(wrong_doc.meta.get("section"))
    new = re.sub(rf"\b{re.escape(g)}\b", w, text)
    if new == text:
        new = f"{section_label(wrong_doc)} applies. {text}"
    if gold_doc.meta.get("act") and wrong_doc.meta.get("act") and gold_doc.meta["act"] != wrong_doc.meta["act"]:
        new = new.replace(gold_doc.meta["act"], wrong_doc.meta["act"])
    return new


class PairBuilder:
    def __init__(self, corpus: Corpus, seed: int):
        self.c = corpus
        self.rng = random.Random(seed)
        self.by_act = collections.defaultdict(list)
        for d in corpus.docs.values():
            if d.kind == "statute":
                self.by_act[d.meta.get("act_short")].append(d)
        self.judgments = [d for d in corpus.docs.values() if d.kind == "judgment"]

    def _near_miss(self, gold_id: str, in_prompt: list[str]):
        gold = self.c.get(gold_id)
        cands = [self.c.get(x) for x in in_prompt if x.split("@")[0] != gold_id and self.c.get(x)]
        if gold is not None and gold.kind == "statute":
            same = [d for d in cands if d.kind == "statute" and d.meta.get("act_short") == gold.meta.get("act_short")]
            cands = same or [d for d in cands if d.kind == "statute"] or cands
        elif gold is not None:
            cands = [d for d in cands if d.kind == "judgment"] or cands
        return self.rng.choice(cands) if cands else None

    def _adjacent(self, gold_id: str):
        gold = self.c.get(gold_id)
        if gold is None or gold.kind != "statute":
            return None
        m = re.match(r"(\d+)", str(gold.meta.get("section")))
        if not m:
            return None
        n = int(m.group(1))
        pool = [d for d in self.by_act[gold.meta.get("act_short")]
                if d.doc_id != gold_id and (mm := re.match(r"(\d+)", str(d.meta.get("section"))))
                and 0 < abs(int(mm.group(1)) - n) <= 3]
        return self.rng.choice(pool) if pool else None

    def rejected_for(self, seed: dict) -> tuple[list[dict], str]:
        chosen = json.loads(seed["chosen"][0]["content"])
        typ, gold = seed.get("type"), list(seed.get("gold_citations") or [])
        in_prompt = prompt_doc_ids(seed["prompt"])
        r = self.rng.random()

        if r < 0.08:   # E8: same content, wrong format
            cites = " ".join(f"[{c}]" for c in chosen["citations"])
            return [{"role": "assistant", "content": f"{chosen['answer']} {cites}".strip()}], "bad_format"

        if seed.get("abstain"):                       # T5 (and any refusal turn)
            top = next((self.c.get(x) for x in in_prompt if self.c.get(x)), None) or self.rng.choice(self.judgments)
            ans = (f"{section_label(top)} covers this: {top.text[:160].strip()}" if top.kind == "statute"
                   else f"This is covered by {top.title[:120]}.")
            return reply(ans, [top.doc_id], False), "hallucinate"

        if not gold:
            return reply("I am not sure. The documents do not contain this.", [], True), "false_refusal"
        gid = gold[0].split("@")[0]

        if typ == "T4":
            doc = self.c.get(gid)
            notes = (doc.meta.get("amended_by") or []) if doc else []
            yrs = [max([int(y) for y in _YEAR.findall(n)] or [0]) for n in notes]
            latest = max(yrs) if yrs else 0
            older = [(n, y) for n, y in zip(notes, yrs) if 0 < y < latest]
            if older and r < 0.70:
                note, y = self.rng.choice(older)
                ans = re.sub(r"reads:.*$", f"reads: {' '.join(note.split())}", chosen["answer"])
                if ans == chosen["answer"]:
                    ans = f"The most recent change was made in {y}: {' '.join(note.split())}"
                return reply(ans, chosen["citations"], False), "old_amendment"
            if r < 0.70:
                return reply("No. This section has not been amended; the documents show no amendment.",
                             chosen["citations"], False), "old_amendment"

        if typ == "T2" and r < 0.55:
            ans = chosen["answer"]
            for pat, rep in _OUTCOME_SWAP:
                if re.search(pat, ans, re.I):
                    return reply(re.sub(pat, rep, ans, count=1, flags=re.I), chosen["citations"], False), "wrong_outcome"

        if r < 0.80:
            wrong = self._near_miss(gid, in_prompt) or self._adjacent(gid)
            kind = "near_miss_doc"
        else:
            wrong = self._adjacent(gid) or self._near_miss(gid, in_prompt)
            kind = "adjacent_sec"
        if r >= 0.92 or wrong is None:
            return reply("I am not sure. The documents provided do not contain the answer.", [], True), "false_refusal"
        gdoc = self.c.get(gid)
        ans = swap_section(chosen["answer"], gdoc, wrong) if (gdoc is not None and gdoc.kind == "statute"
                                                               and wrong.kind == "statute") \
            else chosen["answer"]
        return reply(ans, [wrong.doc_id], False), kind


def main(argv=None):
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", default="data_sft.dpo_seed.jsonl")
    p.add_argument("--out", default="data_dpo.jsonl")
    p.add_argument("--limit", type=int, default=cfg["training"]["max_train_examples"])
    a = p.parse_args(argv)
    builder = PairBuilder(Corpus(), cfg["seeds"][0])
    pairs, stats = [], collections.Counter()
    for s in read_jsonl(a.seeds)[: a.limit]:
        rejected, kind = builder.rejected_for(s)
        if rejected[0]["content"] == s["chosen"][0]["content"]:
            continue
        stats[kind] += 1
        pairs.append({"prompt": s["prompt"], "chosen": s["chosen"], "rejected": rejected,
                      "neg_type": kind, "type": s.get("type"), "session_id": s.get("session_id")})
    write_jsonl(a.out, pairs)
    stats_path = Path(a.out).with_suffix(".stats.json")
    stats_path.write_text(json.dumps({"pairs": len(pairs), "by_negative_type": dict(stats),
                                      "by_question_type": dict(collections.Counter(p["type"] for p in pairs)),
                                      "seed": cfg["seeds"][0]}, indent=2))
    print(f"wrote {len(pairs)} preference pairs to {a.out}; negative types: {dict(stats)}")


if __name__ == "__main__":
    main()
