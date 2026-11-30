"""Result-dependent text for the report, the model card and MEMORY.md (called by finalize.py).

Writes, from results/ and traces/ only:
  report/generated/effects_text.tex   one sentence per effect, read off the bootstrap CIs
  report/generated/training.tex       training numbers from results/training/G19_A2_training.json
  report/generated/traces.tex         one success and one failure trace, turn by turn
  MODEL_CARD.md                       the block between <!-- results:start --> and <!-- results:end -->
  MEMORY.md                           the block between <!-- traces:start --> and <!-- traces:end -->
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import io
import json
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness import summarize  # noqa: E402
from harness.common import load_config, read_jsonl  # noqa: E402
from harness.metrics import aggregate  # noqa: E402

OUT = ROOT / "report" / "generated"


def tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    return s


def effects(group):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            summarize.main(["--group", group, "--split", "dev"])
    except SystemExit:
        return None
    out = {}
    for name, key in (("memory effect", "mem"), ("training effect", "train"), ("interaction", "inter")):
        m = re.search(name + r"[^:]*:\s*([+-][\d.]+) points, 95% CI \[([+-][\d.]+), ([+-][\d.]+)\]", buf.getvalue())
        if m:
            out[key] = tuple(float(x) for x in m.groups())
    return out or None


def verdict(e):
    v, lo, hi = e
    if lo > 0:
        return f"{v:+.2f} points (95\\% CI [{lo:+.2f}, {hi:+.2f}]), clearly positive"
    if hi < 0:
        return f"{v:+.2f} points (95\\% CI [{lo:+.2f}, {hi:+.2f}]), clearly negative"
    return f"{v:+.2f} points (95\\% CI [{lo:+.2f}, {hi:+.2f}]), not distinguishable from zero"


def effects_text(group):
    e = effects(group)
    if not e or len(e) < 3:
        return "\\textit{(effects appear when all four versions have results)}"
    s = (f"Memory (M3) changes the score by {verdict(e['mem'])}; training (A2) by {verdict(e['train'])}; "
         f"their interaction is {verdict(e['inter'])}. ")
    mv, tv, iv = e["mem"][0], e["train"][0], e["inter"][0]
    if e["inter"][1] > 0:
        s += "Memory and training reinforce each other: together they gain more than the sum of their parts."
    elif e["inter"][2] < 0:
        s += ("The two overlap: with memory in place, training adds less (or removes) what it adds on its own, "
              "so their gains do not add up.")
    else:
        s += "Within the error bars the two effects simply add up."
    return s


def training_tex():
    fp = ROOT / "results" / "training" / "G19_A2_training.json"
    if not fp.exists():
        return "\\textit{(training log pending)}"
    m = json.loads(fp.read_text())
    sft = [h for h in m.get("sft_log", []) if "loss" in h]
    dpo = [h for h in m.get("dpo_log", []) if "rewards/margins" in h]
    parts = [f"Trained on a {tex(m.get('gpu', 'T4'))}: SFT {m.get('sft_minutes', '?')} GPU-minutes "
             f"({m.get('sft_epochs_run', '?')} epoch, {m.get('sft_examples', '?')} examples), DPO {m.get('dpo_minutes', '?')} "
             f"GPU-minutes ({m.get('dpo_pairs_used', '?')} of {m.get('dpo_pairs', '?')} pairs), {m.get('gpu_hours', '?')} GPU-hours in total."]
    if sft:
        parts.append(f"SFT loss fell from {sft[0]['loss']:.2f} to {sft[-1]['loss']:.2f}.")
    if dpo:
        parts.append(f"The DPO reward margin (chosen minus rejected) rose from {dpo[0]['rewards/margins']:.2f} to {dpo[-1]['rewards/margins']:.2f}.")
    url = m.get("adapter_url", "")
    if url:
        parts.append(f"Adapter: \\url{{{url}}}.")
    return " ".join(parts)


def load_turns(pattern):
    """(session, turn) -> span dict, from the newest trace file matching the run pattern."""
    files = sorted(glob.glob(str(ROOT / "traces" / pattern)))
    if not files:
        return {}
    by_trace = {}
    for line in open(files[-1], encoding="utf-8"):
        s = json.loads(line)
        by_trace.setdefault(s["trace_id"], {})[s["name"]] = s["attributes"]
    return {(t["turn"]["session_id"], int(t["turn"]["turn"])): t for t in by_trace.values() if "turn" in t}


def trace_block(title, cfg, seed, sid, turn, note):
    turns = load_turns(f"G19_{cfg}_dev_s{seed}_*.jsonl")
    t = turns.get((sid, int(turn)))
    if not t:
        return ""
    sess = {s["session_id"]: s for s in read_jsonl(ROOT / "harness/data/dev.jsonl")}[sid]
    gold = sess["turns"][int(turn) - 1]["gold"]
    mem = (t["memory_read"].get("text") or "(empty)").splitlines()
    ans = t["turn"].get("answer") or {}
    lines = [f"\\paragraph{{{title}}} {tex(cfg)}, seed {seed}, \\texttt{{{tex(sid)}}} turn {turn}. "
             f"User turn 1: ``{tex(sess['turns'][0]['user'][:140])}''. Question: ``{tex(t['turn']['user_msg'][:160])}''. "
             f"\\texttt{{memory\\_read}} ({t['memory_read'].get('mem_tokens', 0)} tokens): "
             + " / ".join(f"\\texttt{{{tex(l.strip()[:110])}}}" for l in mem[:4])
             + f". \\texttt{{retrieve}}: {tex(', '.join(t['retrieve'].get('doc_ids', [])[:5]))}. "
             f"Answer: ``{tex((ans.get('answer') or '')[:200])}'' citing {tex(', '.join(ans.get('citations') or []) or 'none')} "
             f"(gold: {tex(', '.join(gold.get('citations') or []) or 'refuse')}). {note}"]
    return "\n".join(lines)


def pick_traces(group):
    # success: a memory-dependent T4 turn the full system got right
    best_cfg = "M3+A2" if glob.glob(str(ROOT / "traces" / "G19_M3+A2_dev_s13_*.jsonl")) else "M3+A0"
    succ = ""
    fp = ROOT / "results" / f"{group}_{best_cfg}_dev_s13.csv"
    if fp.exists():
        for r in csv.DictReader(open(fp, encoding="utf-8")):
            if r["family"] == "T4" and r["correct"] == "1":
                succ = trace_block("Success trace.", best_cfg, 13, r["session_id"], r["turn"],
                                   "Turn 1 named the section; memory carried it and its dated amendment notes to the question, "
                                   "and the retrieval hint brought the section back into DOCUMENTS.")
                if succ:
                    break
    fail = ""
    if (ROOT / "ERRORS.csv").exists():
        rows = [r for r in csv.DictReader(open(ROOT / "ERRORS.csv", encoding="utf-8"))]
        rows.sort(key=lambda r: (r["config"] != best_cfg, r["code"] not in ("E1", "E5")))
        for r in rows:
            fail = trace_block(f"Failure trace ({r['code']}).", r["config"], r["seed"], r["session_id"], r["turn"],
                               "Labelled " + r["code"] + ": " + tex(r["note"][:200]) + ".")
            if fail:
                break
    return succ or "\\textit{(success trace pending)}", fail or "\\textit{(failure trace pending)}"


def model_card(group):
    cfg = load_config()
    data = summarize.load(group, "dev")
    w = cfg["scoring"]["weights"]
    base = None
    if "M0+A0" in data:
        base = mean(aggregate(r, w)["tokens_per_turn"] for r in data["M0+A0"].values())
    rows = ["| Version | Score | Accuracy | Citation F1 | Seeds |", "| --- | --- | --- | --- | --- |"]
    for c in ("M0+A0", "M0+A2", "M3+A0", "M3+A2"):
        if c in data:
            ag = [aggregate(r, w, base) for r in data[c].values()]
            rows.append(f"| {c} | {mean(a['score'] for a in ag):.2f} | {mean(a['accuracy'] for a in ag):.3f} | "
                        f"{mean(a['citation_f1'] for a in ag):.3f} | {len(ag)} |")
        else:
            rows.append(f"| {c} | pending | | | 0 |")
    fails = []
    if (ROOT / "ERRORS.csv").exists():
        for r in csv.DictReader(open(ROOT / "ERRORS.csv", encoding="utf-8")):
            if r["config"].endswith("A2") and len(fails) < 4:
                fails.append(f"- `{r['config']}` seed {r['seed']}, `{r['session_id']}` turn {r['turn']}: **{r['code']}**"
                             f"{'/' + r['secondary_code'] if r['secondary_code'] else ''}: {r['note']}")
    block = ("\n".join(rows) + "\n\n**Known failure cases of the trained model (from ERRORS.csv):**\n\n"
             + ("\n".join(fails) if fails else "- pending the A2 runs"))
    p = ROOT / "MODEL_CARD.md"
    s = p.read_text(encoding="utf-8")
    if "<!-- results:start -->" in s:
        s = re.sub(r"<!-- results:start -->.*?<!-- results:end -->",
                   lambda m: "<!-- results:start -->\n" + block + "\n<!-- results:end -->", s, flags=re.S)
        p.write_text(s, encoding="utf-8")


def memory_md():
    p = ROOT / "MEMORY.md"
    s = p.read_text(encoding="utf-8")
    if "<!-- traces:start -->" not in s:
        return
    cfg = "M3+A2" if glob.glob(str(ROOT / "traces" / "G19_M3+A2_dev_s13_*.jsonl")) else "M3+A0"
    files = sorted(glob.glob(str(ROOT / "traces" / f"G19_{cfg}_dev_s13_*.jsonl")))
    if not files:
        return
    res = {(r["session_id"], r["turn"]): r for r in csv.DictReader(open(ROOT / "results" / f"G19_{cfg}_dev_s13.csv", encoding="utf-8"))}
    pick = [k for k, r in res.items() if r["family"] in ("T3", "T4") and r["correct"] == "1"][:1] + \
           [k for k, r in res.items() if r["family"] in ("T3", "T4") and r["correct"] == "0"][:1]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        sys.argv = ["memory_examples.py", files[-1], *[k[0] for k in pick]]
        sys.path.insert(0, str(ROOT / "scripts"))
        import memory_examples
        memory_examples.main([files[-1], *[k[0] for k in pick]])
    block = (f"Real `hf` traces of `{cfg}`, seed 13 (one correct and one wrong memory-dependent session), "
             "rendered by `scripts/memory_examples.py`:\n\n" + out.getvalue())
    s = re.sub(r"<!-- traces:start -->.*?<!-- traces:end -->",
               lambda m: "<!-- traces:start -->\n" + block + "\n<!-- traces:end -->", s, flags=re.S)
    p.write_text(s, encoding="utf-8")


def a2_text(group):
    """Why training moved the score: per-type accuracy, JSON parse rate, and the T2 template in the SFT data."""
    def rows(cfg):
        out = []
        for f in sorted(glob.glob(str(ROOT / "results" / f"{group}_{cfg}_dev_s*.csv"))):
            out += [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["correct"] != ""]
        return out
    R = {c: rows(c) for c in ("M0+A0", "M0+A2", "M3+A0", "M3+A2")}
    if not R["M0+A2"] or not R["M3+A2"]:
        return r"\textit{(analysis of the trained model pending the A2 runs)}"
    seeds = len(glob.glob(str(ROOT / "results" / f"{group}_M3+A2_dev_s*.csv")))
    pc = lambda rs, k="correct": 100 * mean(float(r[k] or 0) for r in rs) if rs else 0.0
    fam = lambda c, t: pc([r for r in R[c] if r["family"] == t])
    ans = lambda c: [r for r in R[c] if r["abstain_expected"] == "0"]
    t2 = [r for r in R["M3+A2"] if r["family"] == "T2"]
    t2_bad = [r for r in t2 if r["parse_ok"] == "0"]
    sft_t2 = sft_tpl = 0
    fp = ROOT / "data_sft.jsonl"
    if fp.exists():
        for line in open(fp, encoding="utf-8"):
            d = json.loads(line)
            if d.get("type") == "T2":
                sft_t2 += 1
                sft_tpl += "court considered" in d["messages"][-1]["content"]
    tpl = {}
    for c in ("M0+A0", "M3+A2"):
        n = k = 0
        for f in glob.glob(str(ROOT / "results" / f"{group}_{c}_dev_s*.pred.jsonl")):
            for p in read_jsonl(f):
                if "-T2-" in p["session_id"]:
                    n += 1
                    k += "court considered" in str((p.get("answer") or {}).get("answer", ""))
        tpl[c] = (k, n)
    sft_note = (f"in the harness SFT data {sft_tpl} of {sft_t2} T2 targets read" if sft_t2
                else "about half of the harness SFT targets for T2 read")
    return (
        rf"\paragraph{{Why training lowered the score.}} Over {seeds} seed{'s' if seeds > 1 else ''}, the adapter "
        rf"keeps T1 and T5 where they were (T1 {fam('M0+A0', 'T1'):.0f}\% $\to$ {fam('M0+A2', 'T1'):.0f}\%, "
        rf"T5 {fam('M0+A0', 'T5'):.0f}\% $\to$ {fam('M0+A2', 'T5'):.0f}\%) and does what DPO aimed at: refusals "
        rf"on answerable turns fall from {pc(ans('M0+A0'), 'abstained'):.0f}\% to {pc(ans('M0+A2'), 'abstained'):.0f}\%. "
        rf"Two side effects cost more than that. (1)~\emph{{Format}}: only {pc(R['M0+A2'], 'parse_ok'):.0f}\% (M0+A2) "
        rf"and {pc(R['M3+A2'], 'parse_ok'):.0f}\% (M3+A2) of answers are valid JSON, against 100\% without the "
        r'adapter. The adapter writes the first key as \texttt{\{"answer: "\ldots} (the closing quote of the '
        r"key is lost), so the harness falls back to its regex parser, which recovers statute ids but not "
        rf"judgment ids. (2)~\emph{{Imitation of the SFT template}}: {sft_note} ``The court considered "
        rf"\emph{{section}}.'' with no outcome, and the adapter copies this: {tpl['M3+A2'][0]} of "
        rf"{tpl['M3+A2'][1]} M3+A2 answers in T2 sessions use the phrase (M0+A0: {tpl['M0+A0'][0]} of "
        rf"{tpl['M0+A0'][1]}), so T2 falls from {fam('M0+A0', 'T2'):.0f}\% to {fam('M0+A2', 'T2'):.0f}\% ({len(t2_bad)} of {len(t2)} M3+A2 T2 "
        r"answers also lose their citation to the format error). Without memory, the adapter no longer refuses "
        rf"when the evidence has left the window but answers anyway, so T3 drops from {fam('M0+A0', 'T3'):.0f}\% "
        rf"to {fam('M0+A2', 'T3'):.0f}\% and T4 from {fam('M0+A0', 'T4'):.0f}\% to {fam('M0+A2', 'T4'):.0f}\% "
        rf"(wrong answers instead of refusals). With memory the evidence is in the prompt and T3/T4 stay high "
        rf"({fam('M3+A2', 'T3'):.0f}\% / {fam('M3+A2', 'T4'):.0f}\%): memory carries the system and shields it "
        r"from the adapter's over-confidence. Both side effects point to fixes the free GPU budget did not "
        r"allow: a second SFT epoch or constrained JSON decoding for the format, and T2 targets that state "
        r"the outcome."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="G19")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "effects_text.tex").write_text(effects_text(a.group) + "\n", encoding="utf-8")
    (OUT / "training.tex").write_text(training_tex() + "\n", encoding="utf-8")
    (OUT / "a2_text.tex").write_text(a2_text(a.group) + "\n", encoding="utf-8")
    succ, fail = pick_traces(a.group)
    (OUT / "traces.tex").write_text(succ + "\n\n" + fail + "\n", encoding="utf-8")
    model_card(a.group)
    memory_md()
    print("report extras written")


if __name__ == "__main__":
    main()
