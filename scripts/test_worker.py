"""Secret-test worker for group G19: any number of Colab/Kaggle machines can run this at the same time.

    python scripts/test_worker.py --adapter-path SyedMuhammadHassan/qanoonarena-G19-A2 --parallel 3 --worker zaid1

The 12 runs (4 versions x 3 seeds) are shared through claim files on the `test-claims` branch of the
repository: a worker claims a run, keeps the claim fresh while it runs, and a claim that has not been
refreshed for CLAIM_TTL seconds (machine died) is taken over by the next worker. Every run is a plain,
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


def push_run(stem, msg):
    res = json.loads((ROOT / "results" / f"{stem}.json").read_text())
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
    files = [str(p) for p in (ROOT / "results").glob(f"{stem}.*")] + [str(p) for p in parts.glob(f"{run_id}.jsonl.gz")]
    for _ in range(5):
        sh(["git", "add", "-f"] + files)
        sh(["git", "commit", "-q", "-m", msg])
        pull_main()
        if sh(["git", "push", "-q", "origin", "HEAD:main"]) == 0:
            print(f"pushed {stem}", flush=True)
            return True
        time.sleep(10)
    print(f"PUSH FAILED for {stem}: results stay in results/ on this machine", flush=True)
    return False


def start(stem, cfg, seed, adapter_path):
    mem, ad = cfg.split("+")
    cmd = [sys.executable, "-m", "harness.evaluate", "--group", G, "--memory", mem, "--adapter", ad,
           "--split", "test", "--questions", QUESTIONS, "--seed", str(seed), "--backend", BACKEND[0]]
    if LIMIT[0]:
        cmd += ["--limit", str(LIMIT[0])]
    if ad != "A0":
        cmd += ["--adapter-path", adapter_path]
    env = {k: v for k, v in os.environ.items() if k not in ("QA_M3_BUDGET", "QA_M3_NO_LAW")}
    log = open(ROOT / f"worker_{stem}.log", "w", encoding="utf-8")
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
    order = [(c, s) for s in SEEDS for c in CONFIGS if c in allowed]
    fails = {}
    running = {}   # stem -> (proc, log, cfg, seed, last_heartbeat)
    last_start = 0.0
    while True:
        # finished runs
        for stem, (proc, log, cfg, seed, hb) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                if time.time() - hb > HEARTBEAT:
                    claim_write(stem, a.worker, note=progress(stem))
                    running[stem] = (proc, log, cfg, seed, time.time())
                continue
            log.close()
            del running[stem]
            if rc == 0 and done(stem):
                push_run(stem, f"Add {G} secret-test results {stem} ({a.worker})")
                claim_write(stem, a.worker, done_flag=True)
            else:
                fails[stem] = fails.get(stem, 0) + 1
                print(f"{stem} FAILED (exit {rc}); tail:\n" + (ROOT / f"worker_{stem}.log").read_text(errors="ignore")[-1500:], flush=True)
        # new runs
        if len(running) < a.parallel and time.time() - last_start > a.stagger:
            pull_main()
            claims_sync()
            for cfg, seed in order:
                stem = f"{G}_{cfg}_test_s{seed}"
                if stem in running or fails.get(stem, 0) >= 2 or done(stem) or claim_owner(stem) not in (None, a.worker):
                    continue
                if not claim_write(stem, a.worker):
                    continue
                proc, log = start(stem, cfg, seed, a.adapter_path)
                running[stem] = (proc, log, cfg, seed, time.time())
                last_start = time.time()
                break
            else:
                if not running:
                    claims_sync()
                    left = [f"{G}_{c}_test_s{s}" for c, s in order if not done(f"{G}_{c}_test_s{s}")]
                    if not left:
                        print("all secret-test runs are finished.", flush=True)
                        return
                    print(time.strftime("%H:%M"), "nothing free to take; other workers are running:",
                          [(s, claim_owner(s)) for s in left], flush=True)
        print(time.strftime("%H:%M"), " | ".join(f"{s[4:]}: {progress(s)}" for s in running) or "idle", flush=True)
        time.sleep(60)


if __name__ == "__main__":
    main()
