"""Build every final artefact from the results on GitHub, in one command (no GPU).

    python scripts/finalize.py            # build now with whatever results exist
    python scripts/finalize.py --wait     # wait until all 14 runs are on GitHub, then build and push
    python scripts/finalize.py --push     # build now and push

Steps (the same as FINISH.md):
  1. git pull; check which of the 12 practice runs + 2 ablation runs exist
  2. unpack every per-account trace bundle into traces/ and write the merged bundle
     submission/G19_traces.jsonl.gz with harness.trace_export (checks every turn)
  3. propose 60 error labels across the four versions -> ERRORS.csv
  4. dashboard image, report tables, trace examples, model-card results
  5. compile report/section.pdf
  6. commit and push (with --push or --wait)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
PY = sys.executable
G = "G19"
MAIN = [f"{G}_{c}_dev_s{s}" for c in ("M0+A0", "M3+A0", "M0+A2", "M3+A2") for s in (13, 42, 2026)]
ABL = [f"{G}abl256_M3+A2_dev_s13", f"{G}ablnolaw_M3+A2_dev_s13"]
TEST = [f"{G}_{c}_test_s{s}" for c in ("M0+A0", "M3+A0", "M0+A2", "M3+A2") for s in (13, 42, 2026)]
WANT = MAIN + ABL


def sh(cmd, check=False):
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if out:
        print("\n".join(l for l in out.splitlines() if "pydantic" not in l.lower())[-3000:], flush=True)
    if check and r.returncode:
        raise SystemExit(f"failed: {cmd}")
    return r.returncode, out


def complete(stem):
    fp = ROOT / "results" / f"{stem}.json"
    try:
        return json.loads(fp.read_text()).get("n_sessions", 0) >= (371 if "_test_" in stem else 100)
    except Exception:
        return False


def status():
    have = [s for s in WANT if complete(s)]
    missing = [s for s in WANT if s not in have]
    return have, missing


def build():
    # 2. traces
    bundles = [b for b in glob.glob("submission/*.jsonl.gz") if Path(b).name not in (f"{G}_traces.jsonl.gz",)]
    bundles += sorted(glob.glob("submission/parts/*.jsonl.gz"))    # secret-test runs (scripts/test_worker.py)
    if bundles:
        sh([PY, "scripts/import_traces.py", *bundles])
    # keep only the traces of the runs whose results are submitted (a re-run of the same version and
    # seed, e.g. Zaid's seed-42 practice runs, replaces the earlier run's results and traces)
    keep = set()
    for f in glob.glob("results/*.json") + glob.glob("results/shards/*.json"):
        try:
            m = json.loads(Path(f).read_text())
        except Exception:
            continue
        keep.update([m.get("run_id")] + m.get("assembled_from", []))
    for t in glob.glob("traces/*.jsonl"):
        rid = Path(t).name[:-6]
        stem = rid.rsplit("_", 1)[0]
        if rid not in keep and (Path("results") / f"{stem}.json").exists():
            print("dropping traces of a replaced run:", rid, flush=True)
            os.remove(t)
    for group in (G, f"{G}abl256", f"{G}ablnolaw"):
        sh([PY, "-m", "harness.trace_export", "--group", group])
    # 3. error labels (proposed by rules, spot-checked; see report)
    rc, _ = sh([PY, "scripts/label_errors.py", "--group", G, "--split", "dev", "--n", "60", "--out", "ERRORS_candidates.csv"])
    if rc == 0 and Path("ERRORS_candidates.csv").exists():
        shutil.copy("ERRORS_candidates.csv", "ERRORS.csv")
    # 4. figures, tables, examples, model card
    sh([PY, "scripts/dashboard.py", "--group", G, "--split", "dev"])
    sh([PY, "scripts/make_report_tables.py", "--group", G])
    sh([PY, "scripts/report_extras.py", "--group", G])
    # 5. PDF
    if shutil.which("pdflatex"):
        for _ in range(2):
            sh("cd report && pdflatex -interaction=nonstopmode -halt-on-error section.tex")
        for ext in ("aux", "log", "out"):
            for f in glob.glob(f"report/*.{ext}"):
                os.remove(f)
    else:
        print("pdflatex not found: compile report/section.tex on a machine with LaTeX", flush=True)


def push(msg):
    sh("git add -A results report ERRORS.csv MODEL_CARD.md MEMORY.md DEVIATIONS.md")
    sh("git add -f submission/*.jsonl.gz submission/parts")
    rc, _ = sh(["git", "commit", "-q", "-m", msg])
    if rc == 0:
        for _ in range(3):
            if sh("git pull -q --rebase origin main")[0] == 0 and sh("git push -q origin main")[0] == 0:
                print("pushed", flush=True)
                return
            time.sleep(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true", help="wait for all runs, then build and push")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--with-test", action="store_true", help="also wait for the 12 secret-test runs")
    ap.add_argument("--deadline", default="14:30", help="with --wait: build anyway at this local time (HH:MM)")
    a = ap.parse_args()
    global WANT
    if a.with_test:
        WANT = MAIN + ABL + TEST
    for f in glob.glob("course_data/corpus/*.jsonl"):
        if not (ROOT / "harness" / "corpus" / Path(f).name).exists():
            shutil.copy(f, "harness/corpus/")
    built_for = None
    while True:
        sh("git pull -q --rebase origin main")
        sh([PY, "scripts/assemble_shards.py"])     # secret-test runs done in 4 shards (scripts/test_worker.py)
        have, missing = status()
        print(time.strftime("%H:%M"), f"{len(have)}/{len(WANT)} runs complete; missing: {missing}", flush=True)
        late = time.strftime("%H:%M") >= a.deadline
        if not a.wait or not missing or late:
            if not a.wait or tuple(have) != built_for:
                build()
                built_for = tuple(have)
                if a.push or a.wait:
                    push(f"Final results, traces, error labels, dashboard, tables and report ({len(have)}/{len(WANT)} runs)"
                         if not missing else f"Build report from {len(have)}/{len(WANT)} runs")
            if not a.wait or not missing:
                break
        time.sleep(300)
    print("FINALIZE DONE", flush=True)


if __name__ == "__main__":
    main()
