"""Join the 4 secret-test shards of a run into results/<stem>.{json,pred.jsonl} (see scripts/test_worker.py).

    python scripts/assemble_shards.py            # every run whose 4 shards are present

The prediction lines are copied unchanged, in the order of the question file (shard 1..4 are consecutive
sessions). The manifest is shard 1's manifest with n_sessions / wall_clock_s summed over the shards and
the four shard run_ids listed under "assembled_from"; each shard's own manifest stays in results/shards/.
A run that already has a full results/<stem>.json (one harness call) is left alone.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARDS = 4
SHARD_DIR = ROOT / "results" / "shards"


def main():
    full_n = sum(1 for l in open(ROOT / "course_data" / "secret_test_questions.jsonl", encoding="utf-8") if l.strip())
    stems = sorted({Path(f).name.rsplit(".p", 1)[0] for f in glob.glob(str(SHARD_DIR / "*.p[0-9].json"))})
    for stem in stems:
        out = ROOT / "results" / f"{stem}.json"
        if out.exists() and not json.loads(out.read_text()).get("assembled_from"):
            continue                                   # a single full run exists
        parts = [SHARD_DIR / f"{stem}.p{k}.json" for k in range(1, SHARDS + 1)]
        if not all(p.exists() for p in parts):
            print(f"{stem}: {sum(p.exists() for p in parts)}/{SHARDS} shards")
            continue
        mans = [json.loads(p.read_text()) for p in parts]
        lines = []
        for k in range(1, SHARDS + 1):
            lines += [l for l in open(SHARD_DIR / f"{stem}.p{k}.pred.jsonl", encoding="utf-8") if l.strip()]
        n = sum(m["n_sessions"] for m in mans)
        assert n == full_n, f"{stem}: {n} sessions, expected {full_n}"
        man = dict(mans[0])
        man.update(run_id=f"{stem}_assembled", n_sessions=n,
                   wall_clock_s=round(sum(m["wall_clock_s"] for m in mans), 1),
                   assembled_from=[m["run_id"] for m in mans],
                   note="4 harness.evaluate runs on course_data/secret_shards/part1..4.jsonl (consecutive "
                        "sessions of secret_test_questions.jsonl); prediction lines copied unchanged")
        with open(ROOT / "results" / f"{stem}.pred.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(lines)
        out.write_text(json.dumps(man, indent=2))
        print(f"{stem}: assembled {n} sessions, {len(lines)} turns")


if __name__ == "__main__":
    main()
