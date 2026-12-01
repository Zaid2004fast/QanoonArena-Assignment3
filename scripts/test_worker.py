"""Secret-test worker for group G19: any number of Colab/Kaggle machines can run this at the same time.

    python scripts/test_worker.py --adapter-path SyedMuhammadHassan/qanoonarena-G19-A2 --parallel 3 --worker zaid1

The 12 runs (4 versions x 3 seeds) are shared through claim files on the `test-claims` branch of the
repository: a worker claims a run, keeps the claim fresh while it runs, and a claim that has not been
refreshed for CLAIM_TTL seconds (machine died) is taken over by the next worker.

Free Colab sessions end after ~2 h, shorter than one full run (~4 h), so a run is done in 4 shards of
the question file (course_data/secret_shards/part1..4.jsonl, consecutive sessions, ~233 turns each).
The HF backend re-seeds before every generation and every session starts from an empty memory, so a
session's answers do not depend on which other sessions ran in the same process: the shards give the
same predictions as one run. Each shard is a plain harness.evaluate call; its outputs are stored as
results/shards/<stem>.p<k>.{json,pred.jsonl}, and scripts/assemble_shards.py joins the four. Every run is a plain,
unmodified `python -m harness.evaluate ... --split test --questions <file>` call; up to --parallel runs
share one GPU (the 4-bit model needs ~3 GB). A finished run is pushed to main at once: its
results/<stem>.{json,pred.jsonl} and its trace file (submission/parts/<run_id>.jsonl.gz).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
G = "G19"
QUESTIONS = "course_data/secret_test_questions.jsonl"
CONFIGS = ["M0+A0", "M3+A0", "M0+A2", "M3+A2"]
SEEDS = [13, 42, 2026]
CLAIM_TTL = 40 * 60      # a claim not refreshed for 40 min is free again
HEARTBEAT = 10 * 60
CLAIMS = ROOT.parent / "g19_claims"
SHARDS = 4
SHARD_FILE = "course_data/secret_shards/part{k}.jsonl"
SHARD_DIR = ROOT / "results" / "shards"
LIMIT = [0]
NOPUSH = [False]          # testing only
BACKEND = ["hf"]


def sh(cmd, cwd=ROOT, quiet=True):
    r = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str), capture_output=True, text=True)
    if r.returncode and not quiet:
        print(r.stdout[-800:], r.stderr[-800:], flush=True)
    return r.returncode


def n_sessions():
    with open(ROOT / QUESTIONS, encoding="utf-8") as f:
        n = sum(1 for l in f if l.strip())
    return min(n, LIMIT[0]) if LIMIT[0] else n


def done(stem):
    fp = ROOT / "results" / f"{stem}.json"
    try:
        return json.loads(fp.read_text()).get("n_sessions", 0) >= n_sessions()
    except Exception:
        return False


def shard_size(k):
    with open(ROOT / SHARD_FILE.format(k=k), encoding="utf-8") as f:
        return sum(1 for l in f if l.strip())


def unit_done(unit):
    stem, k = unit.rsplit(".p", 1)
    if done(stem):
        return True
    try:
        return json.loads((SHARD_DIR / f"{unit}.json").read_text()).get("n_sessions", 0) >= shard_size(int(k))
    except Exception:
        return False


# ---- claims (branch test-claims, one file per run) ---------------------------------------------
def claims_repo():
    if not (CLAIMS / ".git").exists():
        url = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        if sh(["git", "clone", "-q", "--depth", "1", "--branch", "test-claims", url, str(CLAIMS)]):
            sys.exit("could not clone the test-claims branch")
        for k in ("user.name", "user.email"):
            v = subprocess.run(["git", "config", k], cwd=ROOT, capture_output=True, text=True).stdout.strip()
            if v:
                sh(["git", "config", k, v], cwd=CLAIMS)


def claims_sync():
    sh(["git", "fetch", "-q", "origin", "test-claims"], cwd=CLAIMS)
    sh(["git", "reset", "-q", "--hard", "origin/test-claims"], cwd=CLAIMS)


def claim_owner(stem):
    fp = CLAIMS / f"{stem}.json"
    if not fp.exists():
        return None
    try:
        c = json.loads(fp.read_text())
    except Exception:
        return None
    if c.get("done") or time.time() - c.get("t", 0) < CLAIM_TTL:
        return c.get("worker")
    return None


def claim_write(stem, worker, done_flag=False, note="") -> bool:
    for _ in range(5):
        claims_sync()
        owner = claim_owner(stem)
        if owner not in (None, worker) and not done_flag:
            return False
        (CLAIMS / f"{stem}.json").write_text(json.dumps({"worker": worker, "t": time.time(), "done": done_flag, "progress": note,
                                                          "when": time.strftime("%Y-%m-%d %H:%M:%S")}))
        sh(["git", "add", "-A"], cwd=CLAIMS)
        sh(["git", "commit", "-q", "-m", f"{worker}: {stem}{' done' if done_flag else ''}"], cwd=CLAIMS)
        if sh(["git", "push", "-q", "origin", "HEAD:test-claims"], cwd=CLAIMS) == 0:
            return True
        time.sleep(3)
    return False


# ---- runs ----------------------------------------------------------------------------------------
def pull_main():
    for _ in range(3):
        if sh(["git", "pull", "-q", "--rebase", "origin", "main"]) == 0:
            return
        sh(["git", "rebase", "--abort"])
        time.sleep(5)


def push_run(unit, msg):
    stem = unit.rsplit(".p", 1)[0]
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("json", "pred.jsonl"):
        shutil.move(str(ROOT / "results" / f"{stem}.{ext}"), str(SHARD_DIR / f"{unit}.{ext}"))
    res = json.loads((SHARD_DIR / f"{unit}.json").read_text())
    run_id = res["run_id"]
    parts = ROOT / "submission" / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    tf = ROOT / "traces" / f"{run_id}.jsonl"
    if tf.exists():
        with open(tf, "rb") as src, gzip.open(parts / f"{run_id}.jsonl.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
    if NOPUSH[0]:
        print(f"(no-push) {stem} ready: {run_id}", flush=True)
        return True
    files = [str(p) for p in SHARD_DIR.glob(f"{unit}.*")] + [str(p) for p in parts.glob(f"{run_id}.jsonl.gz")]
    for _ in range(5):
        sh(["git", "add", "-f"] + files)
        sh(["git", "commit", "-q", "-m", msg])
        pull_main()
        if sh(["git", "push", "-q", "origin", "HEAD:main"]) == 0:
            print(f"pushed {unit}", flush=True)
            return True
        time.sleep(10)
    print(f"PUSH FAILED for {unit}: results stay in results/shards on this machine", flush=True)
    return False


def start(unit, cfg, seed, adapter_path):
    mem, ad = cfg.split("+")
    cmd = [sys.executable, "-m", "harness.evaluate", "--group", G, "--memory", mem, "--adapter", ad,
           "--split", "test", "--questions", SHARD_FILE.format(k=unit.rsplit(".p", 1)[1]), "--seed", str(seed), "--backend", BACKEND[0]]
    if LIMIT[0]:
        cmd += ["--limit", str(LIMIT[0])]
    if ad != "A0":
        cmd += ["--adapter-path", adapter_path]
    env = {k: v for k, v in os.environ.items() if k not in ("QA_M3_BUDGET", "QA_M3_NO_LAW")}
    log = open(ROOT / f"worker_{unit}.log", "w", encoding="utf-8")
    print("$", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log


def progress(stem):
    try:
        t = (ROOT / f"worker_{stem}.log").read_text(encoding="utf-8", errors="ignore")
        return t.replace("\r", "\n").strip().splitlines()[-1][-60:]
    except Exception:
        return "?"


def main():
    global G
    p = argparse.ArgumentParser()
    p.add_argument("--adapter-path", required=True)
    p.add_argument("--parallel", type=int, default=3)
    p.add_argument("--worker", required=True)
    p.add_argument("--only", default="", help="comma list of configs this worker may take (default: any)")
    p.add_argument("--stagger", type=int, default=150, help="seconds between model loads")
    p.add_argument("--group", default=G, help=argparse.SUPPRESS)
    p.add_argument("--backend", default="hf", help=argparse.SUPPRESS)
    p.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--no-push", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    G = a.group
    LIMIT[0], BACKEND[0] = a.limit, a.backend
    NOPUSH[0] = a.no_push
    claims_repo()
    allowed = [c.strip().upper() for c in a.only.split(",") if c.strip()] or CONFIGS
    order = [(c, s, k) for s in SEEDS for c in CONFIGS if c in allowed for k in range(1, SHARDS + 1)]
    fails = {}
    running = {}   # unit -> (proc, log, cfg, seed, last_heartbeat)
    last_start = 0.0
    while True:
        for unit, (proc, log, cfg, seed, hb) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                if time.time() - hb > HEARTBEAT:
                    claim_write(unit, a.worker, note=progress(unit))
                    running[unit] = (proc, log, cfg, seed, time.time())
                continue
            log.close()
            del running[unit]
            stem = unit.rsplit(".p", 1)[0]
            k = int(unit.rsplit(".p", 1)[1])
            try:
                ok = json.loads((ROOT / "results" / f"{stem}.json").read_text()).get("n_sessions", 0) >= shard_size(k)
            except Exception:
                ok = False
            if rc == 0 and ok:
                push_run(unit, f"Add {G} secret-test shard {unit} ({a.worker})")
                claim_write(unit, a.worker, done_flag=True)
            else:
                fails[unit] = fails.get(unit, 0) + 1
                print(f"{unit} FAILED (exit {rc}); tail:\n" + (ROOT / f"worker_{unit}.log").read_text(errors="ignore")[-1500:], flush=True)
        if len(running) < a.parallel and time.time() - last_start > a.stagger:
            pull_main()
            claims_sync()
            busy_stems = {u.rsplit(".p", 1)[0] for u in running}
            for cfg, seed, k in order:
                stem = f"{G}_{cfg}_test_s{seed}"
                unit = f"{stem}.p{k}"
                if stem in busy_stems or fails.get(unit, 0) >= 2 or unit_done(unit) or claim_owner(unit) not in (None, a.worker):
                    continue
                if not claim_write(unit, a.worker):
                    continue
                proc, log = start(unit, cfg, seed, a.adapter_path)
                running[unit] = (proc, log, cfg, seed, time.time())
                last_start = time.time()
                break
            else:
                if not running:
                    left = [f"{G}_{c}_test_s{s}.p{k}" for c, s, k in order if not unit_done(f"{G}_{c}_test_s{s}.p{k}")]
                    if not left:
                        print("all secret-test runs are finished.", flush=True)
                        return
                    print(time.strftime("%H:%M"), "nothing free to take; others are running:", left, flush=True)
        print(time.strftime("%H:%M"), " | ".join(f"{u[4:]}: {progress(u)}" for u in running) or "idle", flush=True)
        time.sleep(60)

if __name__ == "__main__":
    main()
