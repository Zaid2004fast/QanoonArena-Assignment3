"""Unpack trace bundles (from several Colab accounts) back into traces/<run_id>.jsonl.

    python scripts/import_traces.py submission/G19_traces_uni.jsonl.gz submission/G19_traces_baselines.jsonl.gz
    python -m harness.trace_export --group G19            # checks every turn and writes the merged bundle

Spans are copied unchanged; a span already present (same span_id) is not duplicated.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    files = (argv or sys.argv[1:])
    if not files:
        sys.exit(__doc__)
    out_dir = ROOT / "traces"
    out_dir.mkdir(exist_ok=True)
    by_run = defaultdict(list)
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as g:
            for line in g:
                if line.strip():
                    s = json.loads(line)
                    by_run[s["run_id"]].append(s)
    for run_id, spans in sorted(by_run.items()):
        fp = out_dir / f"{run_id}.jsonl"
        seen = set()
        if fp.exists():
            seen = {json.loads(l)["span_id"] for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()}
        with open(fp, "a", encoding="utf-8") as w:
            for s in spans:
                if s["span_id"] not in seen:
                    w.write(json.dumps(s, ensure_ascii=False) + "\n")
                    seen.add(s["span_id"])
    print(f"{len(by_run)} runs written to {out_dir}")


if __name__ == "__main__":
    main()
