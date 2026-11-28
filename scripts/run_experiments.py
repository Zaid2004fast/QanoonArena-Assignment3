"""Resumable Step 5 runner for group G19 (M3 + A2). Wraps harness.evaluate; changes nothing in it.

    # all four versions x three seeds on the practice set
    python scripts/run_experiments.py --adapter-path <hf-id-or-folder> --split dev
    # the secret test
    python scripts/run_experiments.py --adapter-path <...> --split test --questions secret_test_questions.jsonl
    # the memory ablation (Step 5 item 2): M3+A2 with a smaller budget / without the law layer
    python scripts/run_experiments.py --adapter-path <...> --split dev --ablation
    # only some runs (to share the GPU work between members' Colab accounts)
    python scripts/run_experiments.py --adapter-path <...> --configs M0+A0,M3+A0 --seeds 13

Why a wrapper:
  * a run whose results/<stem>.json already exists is skipped, so a Colab disconnect only
    loses the run in progress;
  * for every seed the baseline M0+A0 runs first, because the evaluator reads its
    tokens-per-turn to score the efficiency of the other three versions;
  * --sync-dir copies results/, traces/ and submission/ after every run (e.g. to Google Drive).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.common import load_config  # noqa: E402

# Ablation variants: (group id used in file names, environment for the M3 memory)
ABLATIONS = {
    "G19abl256": {"QA_M3_BUDGET": "256"},     # a quarter of the default memory budget
    "G19ablnolaw": {"QA_M3_NO_LAW": "1"},     # facts and dates only, no law-version layer
}


def stem(group, config, split, seed):
    return f"{group}_{config}_{split}_s{seed}"


EXPECTED = {"n": None}   # sessions in the question file; a shorter run (e.g. --limit 10) is not "done"


def done(group, config, split, seed) -> bool:
    fp = ROOT / "results" / f"{stem(group, config, split, seed)}.json"
    if not fp.exists():
        return False
    try:
        n = json.loads(fp.read_text()).get("n_sessions", 0)
    except json.JSONDecodeError:
        return False
    return n > 0 and (EXPECTED["n"] is None or n >= EXPECTED["n"])


def sync(dst: str | None):
    if not dst:
        return
    for name in ("results", "traces", "submission"):
        src = ROOT / name
        if src.exists():
            shutil.copytree(src, Path(dst) / name, dirs_exist_ok=True)


def evaluate(group, memory, adapter, seed, a, env_extra=None) -> int:
    cmd = [sys.executable, "-m", "harness.evaluate", "--group", group, "--memory", memory, "--adapter", adapter,
           "--split", a.split, "--seed", str(seed), "--backend", a.backend]
    if adapter != "A0" and a.adapter_path:
        cmd += ["--adapter-path", a.adapter_path]
    if a.questions:
        cmd += ["--questions", a.questions]
    if a.limit:
        cmd += ["--limit", str(a.limit)]
    env = dict(os.environ)
    for k in ("QA_M3_BUDGET", "QA_M3_NO_LAW"):     # main runs never inherit ablation switches
        env.pop(k, None)
    env.update(env_extra or {})
    print("$", " ".join(cmd), " ".join(f"{k}={v}" for k, v in (env_extra or {}).items()), flush=True)
    return subprocess.call(cmd, cwd=ROOT, env=env)


def main(argv=None):
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", default="G19")
    p.add_argument("--memory", default="M3")
    p.add_argument("--adapter", default="A2")
    p.add_argument("--adapter-path", default=os.environ.get("QA_ADAPTER_PATH"))
    p.add_argument("--split", default="dev")
    p.add_argument("--questions", default=None)
    p.add_argument("--configs", default="all", help="comma list, e.g. M0+A0,M3+A0 (default: all four)")
    p.add_argument("--seeds", default="all", help="comma list of fixed seeds (default: all three)")
    p.add_argument("--backend", default="hf")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ablation", action="store_true", help="run the memory ablation variants of M3+A2 instead")
    p.add_argument("--ablation-seeds", default="13")
    p.add_argument("--sync-dir", default=None, help="copy outputs here after every run (e.g. a Drive folder)")
    a = p.parse_args(argv)

    if a.split == "test" and not a.questions:
        sys.exit("--split test needs --questions secret_test_questions.jsonl")
    m, t = a.memory.upper(), a.adapter.upper()
    allc = ["M0+A0", f"{m}+A0", f"M0+{t}", f"{m}+{t}"]
    configs = allc if a.configs == "all" else [c.strip().upper() for c in a.configs.split(",")]
    if any(c.endswith(t) for c in configs) and not a.adapter_path and a.backend != "mock":
        sys.exit("A trained version needs --adapter-path (or QA_ADAPTER_PATH).")
    seeds = cfg["seeds"] if a.seeds == "all" else [int(s) for s in a.seeds.split(",")]

    from harness.evaluate import load_sessions
    EXPECTED["n"] = a.limit or len(load_sessions(a.split, a.questions, cfg))
    failures = []
    if a.ablation:
        for seed in [int(s) for s in a.ablation_seeds.split(",")]:
            for group, env in ABLATIONS.items():
                if done(group, f"{m}+{t}", a.split, seed):
                    print(f"skip {stem(group, f'{m}+{t}', a.split, seed)} (done)")
                    continue
                if evaluate(group, m, t, seed, a, env):
                    failures.append(stem(group, f"{m}+{t}", a.split, seed))
                sync(a.sync_dir)
    else:
        for seed in seeds:
            order = sorted(configs, key=lambda c: c != "M0+A0")    # baseline first for every seed
            if "M0+A0" not in order and not done(a.group, "M0+A0", a.split, seed):
                print(f"note: M0+A0 seed {seed} has no results yet; efficiency of the others will default to 1.0")
            for c in order:
                if done(a.group, c, a.split, seed):
                    print(f"skip {stem(a.group, c, a.split, seed)} (done)")
                    continue
                mem, ad = c.split("+")
                if evaluate(a.group, mem, ad, seed, a):
                    failures.append(stem(a.group, c, a.split, seed))
                sync(a.sync_dir)
    if failures:
        sys.exit(f"failed runs: {failures}")
    print("all requested runs are complete.")


if __name__ == "__main__":
    main()
