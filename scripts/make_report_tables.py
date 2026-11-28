"""Write every number table of the report from the unchanged results/ files (Step 6).

    python scripts/make_report_tables.py --group G19

Writes report/generated/*.tex, which report/section.tex \\input{}s:
  main_dev.tex, main_test.tex   rows of the 2x2 table (mean of seeds, 95% bootstrap CI)  [harness.summarize]
  effects_dev.tex               memory / training / interaction effects with CIs              [harness.summarize]
  cost.tex                      latency p50/p95, tokens per turn, training GPU-hours
  ablation.tex                  the memory ablation (budget 256, no law layer, default)
  errors.tex                    counts of E1..E8 per version from ERRORS.csv
  numbers.tex                   \\newcommand macros for numbers quoted in the text
A table whose runs do not exist yet is written as a visible "pending" row, never invented.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness import summarize  # noqa: E402
from harness.common import load_config  # noqa: E402
from harness.metrics import aggregate  # noqa: E402

ORDER = ["M0+A0", "M3+A0", "M0+A2", "M3+A2"]
OUT = ROOT / "report" / "generated"


def pending(cols: int, what: str) -> str:
    return f"\\multicolumn{{{cols}}}{{l}}{{\\textit{{pending: {what}}}}} \\\\\n"


def run_summarize(group: str, split: str) -> tuple[list[str], list[str]]:
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            summarize.main(["--group", group, "--split", split, "--latex"])
    except SystemExit:
        return [], []
    lines = [l for l in buf.getvalue().splitlines() if l.strip()]
    rows = [l for l in lines if not l.startswith("%")]
    effects = [l.lstrip("%") for l in lines if l.startswith("%") and "effect" in l or l.startswith("%interaction")]
    return rows, effects


def main_table(group: str, split: str) -> list[str]:
    rows, effects = run_summarize(group, split)
    by_cfg = {r.split("&")[0].strip(): r for r in rows}
    body ="".join((by_cfg[c] + "\n") if c in by_cfg else
                   f"{c} & \\multicolumn{{6}}{{l}}{{\\textit{{pending: no {split} results}}}} \\\\\n" for c in ORDER)
    (OUT / f"main_{split}.tex").write_text(body, encoding="utf-8")
    return effects


def effects_tex(effects: list[str], split: str, macros: dict):
    lines = []
    for e in effects:
        m = re.match(r"\s*(memory effect|training effect|interaction)[^:]*:\s*([+-][\d.]+) points, 95% CI \[([+-][\d.]+), ([+-][\d.]+)\]", e)
        if m:
            name = {"memory effect": "Mem", "training effect": "Train", "interaction": "Inter"}[m.group(1)]
            macros[f"{name}Effect{split.capitalize()}"] = f"{m.group(2)} [{m.group(3)}, {m.group(4)}]"
            lines.append(f"{m.group(1).capitalize()}: ${m.group(2)}$ points (95\\% CI [${m.group(3)}$, ${m.group(4)}$])")
    txt = ". ".join(lines) + "." if lines else "\\textit{pending: effects need all four versions}"
    (OUT / f"effects_{split}.tex").write_text(txt + "\n", encoding="utf-8")


def cost_tex(group: str, macros: dict):
    cfg = load_config()
    data = summarize.load(group, "dev")
    train = ROOT / "results" / "training" / f"{group}_A2_training.json"
    gpu_h = None
    if train.exists():
        t = json.loads(train.read_text())
        gpu_h = t.get("gpu_hours")
        macros["TrainGPU"] = t.get("gpu", "")
        macros["TrainMinutes"] = f"{t.get('sft_minutes', 0) + t.get('dpo_minutes', 0):.0f}"
        macros["TrainGPUHours"] = f"{gpu_h:.2f}" if gpu_h is not None else "?"
    rows = []
    base = None
    if "M0+A0" in data:
        base = mean(aggregate(r, cfg["scoring"]["weights"])["tokens_per_turn"] for r in data["M0+A0"].values())
    for c in ORDER:
        if c not in data:
            rows.append(f"{c} & \\multicolumn{{4}}{{l}}{{\\textit{{pending}}}} \\\\")
            continue
        aggs = [aggregate(r, cfg["scoring"]["weights"], base) for r in data[c].values()]
        gh = "0" if c.endswith("A0") else (f"{gpu_h:.2f}" if gpu_h is not None else "\\textit{pending}")
        rows.append(f"{c} & {mean(a['latency_p50_ms'] for a in aggs):.0f} & {mean(a['latency_p95_ms'] for a in aggs):.0f}"
                    f" & {mean(a['tokens_per_turn'] for a in aggs):.0f} & {gh} \\\\")
    (OUT / "cost.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def ablation_tex(group: str):
    """Ablation rows recomputed with the SAME baseline tokens as the main runs (seed 13)."""
    cfg = load_config()
    w = cfg["scoring"]["weights"]
    res = ROOT / "results"

    def rows_of(fp):
        with open(fp, encoding="utf-8") as f:
            return list(csv.DictReader(f))

    base_fp = res / f"{group}_M0+A0_dev_s13.csv"
    base = aggregate(rows_of(base_fp), w)["tokens_per_turn"] if base_fp.exists() else None
    variants = [("Memory budget 256 tokens", f"{group}abl256_M3+A2_dev_s13.csv"),
                ("No law-version layer (facts and dates only)", f"{group}ablnolaw_M3+A2_dev_s13.csv"),
                ("Default: budget 768, full graph", f"{group}_M3+A2_dev_s13.csv")]
    out = []
    for name, fn in variants:
        fp = res / fn
        if not fp.exists():
            out.append(f"{name} & \\multicolumn{{4}}{{l}}{{\\textit{{pending}}}} \\\\")
            continue
        a = aggregate(rows_of(fp), w, base)
        mt = mean(int(r["mem_tokens"]) for r in rows_of(fp))
        out.append(f"{name} & {a['score']:.2f} & {a['memory_recall']:.3f} & {mt:.0f} & {a['tokens_per_turn']:.0f} \\\\")
    (OUT / "ablation.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def errors_tex():
    fp = ROOT / "ERRORS.csv"
    rows = []
    if fp.exists():
        with open(fp, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("code", "").startswith("E") and "example row" not in r.get("note", "")]
    lines = []
    for c in ORDER:
        cnt = Counter(r["code"] for r in rows if r["config"] == c)
        if not rows:
            lines.append(f"{c} & \\multicolumn{{9}}{{l}}{{\\textit{{pending}}}} \\\\")
        else:
            lines.append(f"{c} & " + " & ".join(str(cnt.get(f'E{i}', 0)) for i in range(1, 9)) + f" & {sum(cnt.values())} \\\\")
    (OUT / "errors.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", default="G19")
    a = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    macros: dict = {}
    effects_tex(main_table(a.group, "dev"), "dev", macros)
    effects_tex(main_table(a.group, "test"), "test", macros)
    cost_tex(a.group, macros)
    ablation_tex(a.group)
    errors_tex()
    (OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())),
                                     encoding="utf-8")
    print("wrote", ", ".join(sorted(x.name for x in OUT.iterdir())))


if __name__ == "__main__":
    main()
