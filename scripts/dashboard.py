"""Step 4 dashboard: the four versions side by side on score, tokens, speed and wrong citations.

    python scripts/dashboard.py --group G19 --split dev       # -> report/figures/dashboard_dev.png (+ .html)
    python scripts/dashboard.py --group G19 --split test

Every number comes from the unchanged results/ files through harness.metrics / harness.summarize
(mean of the seeds; the score bar carries the 95% bootstrap CI over conversations).
"""
from __future__ import annotations

import argparse
import html
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.common import load_config  # noqa: E402
from harness.metrics import aggregate  # noqa: E402
from harness.summarize import load, summarize_config  # noqa: E402

ORDER = ["M0+A0", "M3+A0", "M0+A2", "M3+A2"]
LABEL = {"M0+A0": "V1 baseline", "M3+A0": "V2 memory", "M0+A2": "V3 training", "M3+A2": "V4 both"}
COLOR = {"M0+A0": "#257de0", "M3+A0": "#f47230", "M0+A2": "#00b894", "M3+A2": "#f2a600"}   # fixed slot order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def collect(group: str, split: str):
    cfg = load_config()
    w = cfg["scoring"]["weights"]
    data = load(group, split)
    if not data:
        sys.exit(f"no results for {group} {split}")
    base_tok = None
    if "M0+A0" in data:
        base_tok = mean(aggregate(r, w)["tokens_per_turn"] for r in data["M0+A0"].values())
    rng = random.Random(0)
    sessions = sorted({r["session_id"] for sr in data.values() for rows in sr.values() for r in rows})
    picks = [[rng.choice(sessions) for _ in sessions] for _ in range(500)]
    out = {}
    for c in [c for c in ORDER if c in data] + [c for c in data if c not in ORDER]:
        seed_rows = data[c]
        aggs = [aggregate(r, w, base_tok) for r in seed_rows.values()]
        point, ci, _ = summarize_config(seed_rows, w, base_tok, picks)
        by_type = defaultdict(list)
        for rows in seed_rows.values():
            for r in rows:
                by_type[r["family"]].append(int(r["correct"]))
        out[c] = {
            "seeds": sorted(seed_rows), "score": point["score"], "ci": ci["score"],
            "tokens": mean(a["tokens_per_turn"] for a in aggs),
            "p50": mean(a["latency_p50_ms"] for a in aggs), "p95": mean(a["latency_p95_ms"] for a in aggs),
            "ungrounded": mean(a["ungrounded_rate"] for a in aggs),
            "memory_recall": point["memory_recall"], "accuracy": point["accuracy"],
            "citation_f1": point["citation_f1"], "abstain_f1": point["abstain_f1"],
            "by_type": {t: mean(v) for t, v in sorted(by_type.items())},
        }
    return out


def bar_panel(ax, cfgs, vals, title, fmt, err=None):
    xs = range(len(cfgs))
    ax.bar(xs, vals, width=0.62, color=[COLOR.get(c, "#999999") for c in cfgs], zorder=2,
           edgecolor="white", linewidth=2)
    if err:
        lo = [v - e[0] for v, e in zip(vals, err)]
        hi = [e[1] - v for v, e in zip(vals, err)]
        ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor=TEXT2, elinewidth=1.2, capsize=4, zorder=3)
    top = max([e[1] for e in err] if err else vals + [0]) or 1
    for x, v in zip(xs, vals):
        ax.text(x, (err[x][1] if err else v) + top * 0.03, fmt(v), ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_ylim(0, top * 1.22)
    ax.set_xticks(list(xs), [LABEL.get(c, c) for c in cfgs], fontsize=8.5, color=TEXT)
    ax.set_title(title, fontsize=11, color=TEXT, loc="left", pad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=TEXT2, labelsize=8, length=0)


def render_png(stats: dict, group: str, split: str, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfgs = list(stats)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), dpi=150)
    fig.patch.set_facecolor("white")
    bar_panel(axes[0][0], cfgs, [stats[c]["score"] for c in cfgs], "Composite score (0-100, 95% CI)",
              lambda v: f"{v:.1f}", [stats[c]["ci"] for c in cfgs])
    bar_panel(axes[0][1], cfgs, [stats[c]["tokens"] for c in cfgs], "Tokens per turn (in + out)", lambda v: f"{v:,.0f}")
    bar_panel(axes[0][2], cfgs, [stats[c]["p50"] / 1000 for c in cfgs], "Latency p50 (seconds)",
              lambda v: f"{v:.1f}s" if v >= 1 else f"{v:.2f}s")
    bar_panel(axes[1][0], cfgs, [100 * stats[c]["ungrounded"] for c in cfgs], "Turns with an ungrounded citation (%)",
              lambda v: f"{v:.1f}%")
    bar_panel(axes[1][1], cfgs, [100 * stats[c]["memory_recall"] for c in cfgs], "Memory recall (%)",
              lambda v: f"{v:.0f}%")
    ax = axes[1][2]
    types = sorted({t for c in cfgs for t in stats[c]["by_type"]})
    width = 0.8 / max(1, len(cfgs))
    for i, c in enumerate(cfgs):
        xs = [j + (i - (len(cfgs) - 1) / 2) * width for j in range(len(types))]
        ax.bar(xs, [100 * stats[c]["by_type"].get(t, 0) for t in types], width=width * 0.92,
               color=COLOR.get(c, "#999"), label=LABEL.get(c, c), zorder=2, edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(types)), types, fontsize=9, color=TEXT)
    ax.set_ylim(0, 110)
    ax.set_title("Accuracy by question type (%)", fontsize=11, color=TEXT, loc="left", pad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", colors=TEXT2, labelsize=8, length=0)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    seeds = ", ".join(f"{c}: {len(stats[c]['seeds'])}" for c in cfgs)
    fig.suptitle(f"QanoonArena group {group}: four versions on the {split} set", x=0.01, ha="left",
                 fontsize=14, color=TEXT, fontweight="bold")
    fig.text(0.01, 0.935, f"M3 = temporal graph memory, A2 = QLoRA SFT + DPO. Mean over seeds ({seeds}). "
                          f"Source: results/{group}_*_{split}_s*.csv", fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    print("wrote", out)


def render_html(stats: dict, group: str, split: str, png: Path, out: Path):
    head = ["Version", "Score [95% CI]", "Accuracy", "Citation F1", "Abstain F1", "Memory recall",
            "Tokens/turn", "p50 ms", "p95 ms", "Ungrounded turns"]
    rows = []
    for c, s in stats.items():
        rows.append([f"{LABEL.get(c, c)} ({c})", f"{s['score']:.2f} [{s['ci'][0]:.2f}, {s['ci'][1]:.2f}]",
                     f"{s['accuracy']:.3f}", f"{s['citation_f1']:.3f}", f"{s['abstain_f1']:.3f}",
                     f"{s['memory_recall']:.3f}", f"{s['tokens']:.0f}", f"{s['p50']:.0f}", f"{s['p95']:.0f}",
                     f"{100 * s['ungrounded']:.1f}%"])
    table = "<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>" + "".join(
        "<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in r) + "</tr>" for r in rows) + "</table>"
    out.write_text(f"""<!doctype html><meta charset="utf-8"><title>{group} dashboard</title>
<style>body{{font-family:system-ui,sans-serif;background:#fff;color:#191919;margin:24px}}
table{{border-collapse:collapse;font-size:14px;margin-top:16px}}td,th{{border-bottom:1px solid #e6e6e6;padding:6px 10px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}img{{max-width:100%}}</style>
<h1>QanoonArena {group}: {split} set</h1><img src="{png.name}" alt="dashboard">{table}""", encoding="utf-8")
    print("wrote", out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", default="G19")
    p.add_argument("--split", default="dev")
    p.add_argument("--out-dir", default=str(ROOT / "report" / "figures"))
    a = p.parse_args(argv)
    stats = collect(a.group, a.split)
    png = Path(a.out_dir) / f"dashboard_{a.split}.png"
    render_png(stats, a.group, a.split, png)
    render_html(stats, a.group, a.split, png, png.with_suffix(".html"))


if __name__ == "__main__":
    main()
